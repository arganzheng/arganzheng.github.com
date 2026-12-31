---
layout: post
series: operator-engineering
title: "算子工程（11）：多硬件生态的形态与兼容"
subtitle: "Multi-Hardware Ecosystems: How Operators Are Supplied, Plugged In and Kept Compatible"
tags: [Operator, Kernel, PyTorch, vLLM, Hardware, Architecture, AI-Infra]
catalog: true
date: 2026-09-12
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布）；PyTorch 是 v2.14.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

前面各篇的例子几乎都跑在一块 H100 上。可 vLLM 不只跑在 H100 上，同一份代码还要支持：

- [ROCm](# "tip: AMD 的 GPU 软件栈，相当于 CUDA 在 AMD GPU 上的对应物；HIP 是它的 C++ 编程接口。")：AMD 的 GPU；
- [XPU](# "tip: PyTorch 和 vLLM 对 Intel GPU 的设备名。")：Intel 的 GPU；
- [TPU](# "tip: Tensor Processing Unit，Google 的张量加速器。")：Google 的加速器；
- CPU；
- 以及 vLLM 根本不认识的新卡。

每种硬件上，算子从哪里来？怎样做到加一种硬件、不用把框架改一遍？

贯穿全篇的例子还是 Llama 解码层，但换一块卡。假设有一块新加速卡，下文叫它 `mycard`，要以 out-of-tree（树外，即代码不进 vLLM 主仓库）插件的方式接进 vLLM v0.35.0。什么都不做的时候，Llama 第一层的这两行会这样：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer 里的两处调用（v0.35.0，节选）"
hidden_states = self.input_layernorm(hidden_states)
...
attn_output = self.attn(q, k, v)
```

- **第一行能跑，但可能很慢**。手写的 RMSNorm kernel 只有 CUDA、ROCm、XPU 三种，新卡上只剩参考实现，也就是一串 PyTorch 的基本运算（平方、求均值、乘……）。新卡没实现哪个，哪个就退回 CPU 去算；
- **第二行直接报错**：attention 没有这样的参考实现，vLLM 问不到该用谁，抛出 `ValueError("Invalid attention backend for mycard")`。

本文的核心问题是：

> **接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？[^q0] 面对算子分布形态不同的几种硬件生态，框架怎样同时兼容？[^q1]**

## 一、总览

本文按**一块新卡接进来要经过的路径**来组织：第二章讲现有几种硬件生态各层的算子由谁提供，第三、四章讲新卡怎样先接进 PyTorch、再接进 vLLM，第五章用 Llama 的 RMSNorm 与 attention 把两层接入走一遍，第六章清点接进来之后哪些算子有、哪些缺、缺了怎么回退，第七章算兼容多种硬件的总账。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一块新卡从生态形态到兼容成本
flowchart TB
    C2["<b>生态形态（第二章）</b><br/>• 软件栈七层，各层由谁提供<br/>• hipify 改得了名字，改不了 warp 宽度<br/>• 代码放在主仓库里还是外面"]
    subgraph GP["接入（第三到五章）"]
        direction TB
        C3["<b>PyTorch 侧接入（第三章）</b><br/>• PrivateUse1 分发键与设备运行时<br/>• 最小算子集合与 CPU 回退"]
        C4["<b>vLLM 侧接入（第四章）</b><br/>• vllm.platform_plugins 与 Platform 接口<br/>• Llama 用到的四个扩展点"]
        C5["<b>贯穿例子（第五章）</b><br/>• RMSNorm：登记插件的子类，确认开关打开<br/>• attention：自己的 AttentionBackend<br/>• 验收与排查"]
        C3 -- "再接推理引擎" --> C4
        C4 -- "扩展点落到一个模型上" --> C5
    end
    subgraph GC["覆盖与代价（第六、七章）"]
        direction TB
        C6["<b>覆盖矩阵与回退（第六章）</b><br/>• 平台 × 能力、平台 × 实现、格式 × 平台<br/>• 四条回退路径的代价<br/>• LoRA 与 MoE 默认不可用"]
        C7["<b>兼容的成本（第七章）</b><br/>• N 个平台 × M 种格式的实现与测试<br/>• 让硬件差异留在插件里"]
        C6 -- "每格都要写、要测" --> C7
    end
    C2 -- "先接框架底座" --> C3
    C5 -- "两个算子跑通了，其余的呢" --> C6
    classDef eco fill:#fff3e0,stroke:#b45309
    classDef plug fill:#e3f2fd,stroke:#1565c0
    classDef cost fill:#e8f5e9,stroke:#2e7d32
    class C2 eco
    class C3,C4,C5 plug
    class C6,C7 cost
```

**说明**：

- **现状：生态形态**：一块卡的软件栈分七层，以 vLLM `vllm/platforms/` 下的平台类和各平台的依赖为证据，比较几种生态每层由谁提供；ROCm 怎样用 hipify 和「HIP 冒充 CUDA」复用 CUDA 的代码，复用不了的地方在哪（[第二章](#二生态形态各层算子由谁提供)）。
- **接入 ① PyTorch 侧**：PyTorch v2.14.0 给 out-of-tree 设备留的 `PrivateUse1` 分发键与自动加载机制，最小算子集合与 CPU 回退（[第三章](#三pytorch-侧的接入privateuse1)）。
- **接入 ② vLLM 侧**：`vllm.platform_plugins` 平台插件、`Platform` 接口与 Llama 用到的四个扩展点（[第四章](#四vllm-侧的接入out-of-tree-平台插件)）。
- **接入 ③ 贯穿例子**：把两层接入落到 `mycard` 上，让 Llama 的 RMSNorm 与 attention 跑起来，再验收它算得对、真被选中，以及跑不起来、跑得慢时怎么查（[第五章](#五贯穿例子让-llama-的-rmsnorm-与-attention-在新卡上跑起来)）。
- **覆盖 ① 覆盖矩阵与回退**：三张矩阵列出哪些算子有、哪些缺，四条回退路径各付什么代价，以及 LoRA、MoE 在新卡上还缺什么（[第六章](#六覆盖矩阵与回退)）。
- **覆盖 ② 兼容的成本**：同一个算子在多平台、多格式下的实现与测试数量，以及不让硬件差异进入框架核心的设计（[第七章](#七兼容的成本)）。

本文用到的两个接入层，以及每一层留给硬件的扩展点：

| 层 | 新卡在这一层是什么 | 扩展点（源码原名） | 发现方式 |
|---|---|---|---|
| PyTorch v2.14.0 | 一个 `PrivateUse1` 设备，改名为 `mycard` | `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`<br/>`C10_REGISTER_GUARD_IMPL`、`REGISTER_ALLOCATOR`<br/>`torch.utils.rename_privateuse1_backend` | entry point 组 `torch.backends` |
| vLLM v0.35.0 | 一个 `PlatformEnum.OOT` 平台 | `Platform` 子类<br/>`CustomOp.forward_oot`、`register_oot`<br/>`PluggableLayer.register_oot`<br/>`register_backend`、`register_linear_kernel` | entry point 组 `vllm.platform_plugins` 与 `vllm.general_plugins` |

Table: 新卡在 PyTorch 与 vLLM 两层的扩展点

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 生态形态 | 软件栈七层与 Llama 一层的算子来源<br/>厂商库覆盖到哪一层、hipify<br/>hipify 改不了的 warp 宽度<br/>kernel 代码放在主仓库里还是外面 |
| 三 | PyTorch 侧的接入 | 分发键<br/>out-of-tree 设备扩展要注册的东西<br/>最小算子集合与 CPU 回退<br/>编译器的设备接口 |
| 四 | vLLM 侧的接入 | entry point 与 `current_platform` 的解析<br/>`Platform` 接口<br/>Llama 用到的四个扩展点 |
| 五 | 贯穿例子 | 插件包的骨架<br/>启动时的调用顺序<br/>RMSNorm、attention、其余算子<br/>插件里写了什么、没碰什么<br/>验收<br/>症状、定位与修法 |
| 六 | 覆盖矩阵与回退 | 平台 × 能力<br/>平台 × 实现<br/>格式 × 平台<br/>四条回退路径与代价<br/>LoRA 与 MoE |
| 七 | 兼容的成本 | N × M 的实现与测试<br/>漏进核心的硬件差异<br/>每个平台一套 CI<br/>让差异留在插件里的设计 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |
| 十 | 附录 | 接入的症状、定位与修法 |

Table: 本文的章节安排

## 二、生态形态：各层算子由谁提供

> **同样跑一层 Llama，CUDA、ROCm、XPU、TPU、CPU 上的算子各由谁提供？[^q2]**

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)把算子库分成四层：硬件厂商库、独立领域库、框架与编译器、引擎专属。那篇的例子只有 CUDA。换到别的硬件，同样四层还在，但每层由谁来填、填得有多满，各不相同。

### 1. Llama 一层在五个平台上的算子来源

一块加速卡要跑起一行 `self.input_layernorm(hidden_states)`，从下往上要靠七层软件，合起来叫这块卡的**软件栈**：

| 软件栈的层 | 做什么 | 属于四层里的哪层 |
|---|---|---|
| 运行时与驱动 | 分配显存、启动 kernel、管理流。CUDA 上是 CUDA runtime，AMD GPU 上是 HIP runtime，Intel GPU 上是 SYCL 运行时 | 不在四层里：没有算子 |
| 编译器 | 把 kernel 源码编成这块卡的机器码。CUDA C++ 用 NVIDIA 的 `nvcc`，AMD 用基于 LLVM 的 HIP 编译器（vLLM 的 CMake 里是 `enable_language(HIP)`），Intel 用 oneAPI 的 `icpx` 编 [SYCL](# "tip: Khronos 制定的单源 C++ 异构编程标准，Intel GPU 的 kernel 主要用它写。") 代码；[Triton](# "tip: 用 Python 写分块 kernel 的语言与编译器；同一份 Triton 代码可以编到 NVIDIA、AMD、Intel 等多个后端。") 在三家都有后端 | 不在四层里：它编别人写的算子 |
| 厂商基础库 | GEMM、卷积、集合通信这类最通用的算子，由硬件厂商自己写、自己调 | 硬件厂商库 |
| PyTorch 设备层 | 给这块卡一个设备名（`cuda`、`xpu`）和一个分发键，ATen 的几千个算子按分发键找到这块卡上的实现 | 框架与编译器 |
| 领域库与模板 | attention、MoE 这类大模型专用算子，以及写 GEMM 用的 C++ 模板 | 独立领域库 |
| 引擎专属 kernel | vLLM 自己写的 RMSNorm、RoPE、KV cache 写入等，编成 Python 扩展模块 | 引擎专属 |
| vLLM 平台类 | 告诉 vLLM 这块卡上每个算子默认选谁、能力开不开 | 不在四层里：只选算子，不算 |

Table: 一块卡的软件栈分七层，其中四层提供算子

那篇只问「算子由谁写」，所以是四层；接入一块新卡还要带上驱动、编译器和平台类，所以多出三层。

四种接入方式的每一层由谁提供：

![四种硬件生态的软件栈分层与提供方](/img/in-post/multi-hardware-ecosystems-and-compatibility-stacks.svg)

**说明**：

- 按列看颜色。CUDA 一列有三种颜色：厂商（NVIDIA）、第三方领域库（FlashInfer、FlashAttention 分支、CUTLASS）、vLLM 主仓库。ROCm 一列的领域库层是厂商色，AMD 自己提供了 AITER 和 CK；
- 按行看 PyTorch 设备层：ROCm 与 CUDA 写的都是 `cuda` / `CUDA` 键，PyTorch 把 AMD GPU 也当作 `cuda` 设备，第 2 节讲这是怎么做到的；
- mycard 一列几乎全是绿色：除了 PyTorch 预留给它的一个分发键 `PrivateUse1`，每一层都要设备方自己带来。**一块新卡的接入工作量，就是这一列绿格子的数量。**

vLLM v0.35.0 的 `vllm/platforms/` 下有五个内置平台的探测函数（`builtin_platform_plugins` 里的 `tpu`、`cuda`、`rocm`、`xpu`、`cpu`），每个平台一个类。TPU 不在上图里：它的平台类和 kernel 都在外部包 `tpu-inference` 里，vLLM 仓库里看不到它的栈。把 Llama 一层用到的算子按平台列出来，来源如下：

| 层 | CUDA | ROCm | XPU | TPU | CPU |
|---|---|---|---|---|---|
| 平台类 | `cuda.py` 的 `CudaPlatformBase` | `rocm.py` 的 `RocmPlatform` | `xpu.py` 的 `XPUPlatform` | `tpu.py` 只有 20 行，把 `TpuPlatform` 指向外部包 `tpu_inference` | `cpu.py` 的 `CpuPlatform`（AMD Zen 上另有 `ZenCpuPlatform`） |
| PyTorch 设备名 / 分发键 | `cuda` / `CUDA` | `cuda` / `CUDA` | `xpu` / `XPU` | 由外部包决定 | `cpu` / `CPU` |
| 稠密 GEMM | 少数形状走 vLLM 用 CuTe DSL 写的 skinny GEMM<br/>其余 `F.linear` → cuBLAS、cuBLASLt | vLLM 的 skinny GEMM（`wvSplitK` 等）<br/>少数形状走 AITER 的 GEMM<br/>其余 `F.linear` → hipBLASLt | `F.linear`（PyTorch 的 XPU 实现） | 由外部包决定 | zentorch（Zen）<br/>`weight_packed_linear`<br/>oneDNN<br/>最后 `F.linear` |
| attention | vLLM 维护的 FlashAttention 分支<br/>FlashInfer<br/>Triton | vLLM 的 `ROCM_ATTN`<br/>AITER<br/>Triton | `vllm_xpu_kernels` 的 FlashAttention<br/>Triton | 由外部包决定 | vLLM 的 `CPU_ATTN` |
| 归一化、激活等小算子 | `vllm._C_stable_libtorch` | `vllm._C_stable_libtorch`<br/>`vllm._C`、`vllm._rocm_C`<br/>AITER | `vllm_xpu_kernels._C` | 由外部包决定 | `vllm._C` / `_C_AVX512` / `_C_AVX2` |
| 集合通信 | NCCL（`libnccl.so.2`）<br/>custom all-reduce | RCCL（`librccl.so.1`）<br/>custom all-reduce（gfx94、gfx95） | xccl（`XpuCommunicator`） | 由外部包决定 | gloo（`CpuCommunicator`） |
| 领域库与模板 | CUTLASS v4.7.1<br/>CuTe DSL 4.8.0<br/>FlashInfer 0.7.6.post1<br/>cuDNN frontend | AITER v0.1.30.post2 | `vllm_xpu_kernels` 0.1.18 | `tpu-inference` 0.32.0 | zentorch（可选） |

Table: Llama 一层的算子在五个平台上的来源（vLLM v0.35.0）

**说明**（表里各项在源码里的出处）：

- **设备名与分发键**：各平台类的 `device_type`、`dispatch_key`；
- **稠密 GEMM**：`vllm/model_executor/layers/utils.py` 的 `dispatch_unquantized_gemm`，按平台返回不同的函数，不认识的平台返回 `F.linear`；
- **通信库**：`vllm/utils/nccl.py`，按 PyTorch 是 CUDA 版还是 ROCm 版加载不同的动态库；
- **版本号**：`requirements/` 下各平台的清单、`CMakeLists.txt` 和 ROCm 的 Dockerfile。

[cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它的轻量版接口，可以选算法、融合 epilogue。")、[cuDNN](# "tip: NVIDIA 的深度神经网络原语库：卷积、归一化、attention 等。")、[CUTLASS](# "tip: CUDA Templates for Linear Algebra Subroutines，NVIDIA 开源的 GEMM 与卷积 C++ 模板库；CuTe DSL 是它的 Python 前端。")、[RCCL](# "tip: ROCm Communication Collectives Library，AMD 对应 NCCL 的集合通信库，接口与 NCCL 相同。")、[hipBLASLt](# "tip: AMD 对应 cuBLASLt 的 GEMM 库；rocBLAS 对应 cuBLAS。")、[AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库，覆盖 attention、MoE、归一化、GEMM 等。") 这几个名字下文直接使用。

### 2. 厂商库覆盖到哪一层

同样四层，三种生态填法不同。

#### 2.1 CUDA：厂商库覆盖底下两层，领域库由第三方填满

- NVIDIA 自己提供：厂商基础库（cuBLAS、cuDNN、NCCL）和 kernel 模板（CUTLASS、CuTe DSL）；
- 领域团队和社区提供：再往上的 FlashAttention、FlashInfer、DeepGEMM。

vLLM 的 CUDA 依赖里，后面这一层最厚：`requirements/cuda.txt` 除 PyTorch 外还钉了 FlashInfer、CuTe DSL、TileLang 等十几个包，构建时再拉进 CUTLASS 和自己维护的 FlashAttention 分支。

#### 2.2 ROCm：接口与 CUDA 一一对应，领域库由厂商自己提供

ROCm 的每个基础库都对着 CUDA 的一个：

| CUDA | ROCm | 做什么 |
|---|---|---|
| cuBLAS、cuBLASLt | rocBLAS、hipBLASLt | 矩阵乘 |
| cuDNN | [MIOpen](# "tip: AMD 对应 cuDNN 的深度学习原语库。") | 卷积、归一化 |
| NCCL | RCCL | 多卡通信 |
| CUTLASS | [CK](# "tip: Composable Kernel，AMD 的 kernel 模板库，地位相当于 CUTLASS。") | 写矩阵乘 kernel 的模板 |

Table: CUDA 与 ROCm 的基础库对应关系

对应到连 PyTorch 都不区分：ROCm 版 PyTorch 有意沿用 `torch.cuda` 接口，AMD GPU 的设备名就是 `cuda`。所以 vLLM 的 `RocmPlatform` 里，`device_type` 是 `"cuda"`、`dispatch_key` 是 `"CUDA"`。

差别在上面的领域库层：ROCm 上这一层主要由 AMD 自己的 AITER 提供。在 vLLM 里，AITER 一家就提供了 RMSNorm 与 RoPE 的 kernel、两个 attention 后端（`ROCM_AITER_FA`、`ROCM_AITER_UNIFIED_ATTN`），还有低比特线性层的多个候选。

#### 2.3 hipify：同一份源码改个名字，在两种 GPU 上各编一次

两家的对应从最底下的编程接口就开始了。**HIP**（Heterogeneous-compute Interface for Portability）是 ROCm 的 C++ 编程接口，几乎逐个照着 CUDA 起名。所以把一份 CUDA 源码搬到 ROCm，大部分工作是**改名字**，有工具自动做，叫 **hipify**。它改得了什么、改不了什么：

![hipify 逐行处理 CUDA 源码：改得了名字，改不了语义](/img/in-post/multi-hardware-ecosystems-and-compatibility-hipify.svg)

PyTorch 自带一份 hipify（`torch/utils/hipify/`），靠的就是一张对照表，v2.14.0 里有：

| 映射表 | 条目数 | 例子 |
|---|---:|---|
| `CUDA_TYPE_NAME_MAP`（类型） | 261 | `cudaDeviceProp` → `hipDeviceProp_t` |
| `CUDA_INCLUDE_MAP`（头文件） | 62 | `cub/cub.cuh` → `hipcub/hipcub.hpp` |
| `CUDA_IDENTIFIER_MAP`（函数与常量） | 2390 | `cudaMalloc` → `hipMalloc`，`cublasGemmEx` → `hipblasGemmEx` |
| `CUDA_SPECIAL_MAP`（库函数） | 652 | cuBLAS、cuRAND、cuSPARSE 等的函数名 |
| `PYTORCH_SPECIFIC_MAPPINGS`（PyTorch 自己的名字） | 39 | `USE_CUDA` → `USE_ROCM`，`CUDA_VERSION` → `TORCH_HIP_VERSION` |

Table: PyTorch v2.14.0 hipify 映射表的条目数

五张表合计 3404 条，另有 11 条只在设备代码里替换的数学函数（`MATH_TRANSPILATIONS`）。

vLLM 构建 ROCm 版时，CMake 先跑一个 `hipify_all` 目标（`cmake/utils.cmake`），用 `cmake/hipify.py` 调 PyTorch 的 `hipify()` 把 `csrc/` 下的 `.cu` 改写成 `.hip` 放进构建目录，再交给 HIP 编译器。同一个 `csrc/layernorm_kernels.cu` 就这样编了两次：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一份 layernorm_kernels.cu 在 CUDA 与 ROCm 上的构建路径（vLLM v0.35.0）
flowchart TB
    SRC["<b>csrc/layernorm_kernels.cu</b><br/>• rms_norm_kernel 与 fused_add_rms_norm_kernel<br/>• 规约用 cub::BlockReduce"]
    NV["<b>nvcc</b><br/>• 按 CUDA_SUPPORTED_ARCHS 里的架构编码"]
    HF["<b>hipify_all</b><br/>• cmake/hipify.py 调 torch.utils.hipify<br/>• cub → hipcub，cudaXxx → hipXxx"]
    HC["<b>HIP 编译器</b><br/>• 按 gfx942、gfx950 等目标架构编码"]
    SO["<b>_C_stable_libtorch.abi3.so</b><br/>• STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops)<br/>• CUDA 版与 ROCm 版 wheel 里各一份"]
    SRC -- "CUDA 构建" --> NV
    SRC -- "ROCm 构建" --> HF
    HF -- ".hip 源码" --> HC
    NV --> SO
    HC --> SO
```

**说明**：

- 两条路最后注册在**同一个分发键 `CUDA`** 上。ROCm 版 PyTorch 里「CUDA」指的就是 AMD GPU：用户写 `x.cuda()`，张量放到 AMD GPU 上，看 `torch.version.hip` 不为空才知道是 ROCm 版。PyTorch 源码管这个叫「HIP masquerading as CUDA」（HIP 冒充 CUDA）；
- 改名工具加上这层冒充，就是本文说的 **CUDA 兼容层**：上层代码照写 CUDA 的名字，实际跑在另一家的硬件上；
- 调用这个 kernel 的 Python 函数在 ROCm 上还多一步：`vllm/kernels/vllm_c.py` 的 `rms_norm` 在 `IS_ROCM` 时把超过 2 维或不连续的输入先 `reshape` 成 2 维再调 kernel。**同一个函数里，Python 侧也可能有平台分支**。

#### 2.4 XPU、TPU：引擎这一层的 kernel 由主仓库之外的包提供

Intel GPU 的 kernel 用 SYCL 写，和 CUDA 不是改个名字就能互换的，也没有对应 hipify 的工具，所以算子是**另写一份**：

- PyTorch 里，XPU 有自己的分发键，算子来自单独的仓库 torch-xpu-ops；
- vLLM 里，XPU 的 kernel 不在 `csrc/`，来自外部包 `vllm_xpu_kernels`，平台类启动时导入它。

TPU 走得更远，连平台类都在外部包 `tpu_inference` 里，vLLM 仓库里只剩一个 20 行的转发文件。

### 3. hipify 改不了的：warp 宽度

改名只能对上名字，对不上语义。一个常见的例子是 [warp](# "tip: GPU 上一起执行同一条指令的一组线程。") 宽度：NVIDIA 一个 warp 32 个线程；AMD CDNA 架构（MI200、MI300 一代，编译宏 `__GFX9__`）一个 wavefront 64 个线程。kernel 里凡是「同一个 warp 的线程互相求和」的代码，都和这个宽度有关。

把宽度写死成 32，在 64 线程的 wavefront 上会怎样？下图用 8 个线程代表 64 线程的 wavefront，代码写死的宽度是一半。蝶形规约的每一轮里，每个线程和固定距离外的那个线程交换部分和、相加：

![写死 warp 宽度的规约在更宽的 wavefront 上少做一轮](/img/in-post/multi-hardware-ecosystems-and-compatibility-warp-reduce.svg)

**说明**：

- 上半从「写死的宽度 ÷ 2」开始折半，少了跨越前后两半的那一轮。线程 0 拿到 10，正确的和是 24，**不报错，数值悄悄变小**；
- 下半从 `WARP_SIZE / 2` 开始，多一轮，8 个线程都拿到 24；
- 换成真实宽度：CUDA 写法依次交换 16、8、4、2、1，5 轮。64 个线程各持一个 1 时，线程 0 拿到 32，不是 64；
- 放进 RMSNorm（各线程的部分和相同时）：平方和少一半，均值小一半，缩放系数 $$1/\sqrt{\text{均值}}$$ 大 $$\sqrt{2} \approx 1.414$$ 倍，输出整体偏大 41%。

vLLM 的 `csrc/core/cuda_compat.h` 为此手写了一层宏：

```cpp title="csrc/core/cuda_compat.h：warp 宽度与 shuffle 的两套写法（vLLM v0.35.0，节选）"
#ifdef USE_ROCM
struct Utils {
  // !ref warp64 +6
  static __device__ constexpr int get_warp_size() {
  #ifdef __GFX9__
    return 64;
  #else
    return 32;
  #endif
  }
};
  #define WARP_SIZE Utils::get_warp_size()
#else
  #define WARP_SIZE 32
#endif

#ifndef USE_ROCM
  // !ref shfl +4
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) \
    __shfl_xor_sync(uint32_t(-1), var, lane_mask)
#else
  #define VLLM_SHFL_XOR_SYNC(var, lane_mask) __shfl_xor(var, lane_mask)
#endif
```

节选省略了 `get_warp_size` 的主机端版本（运行时查 `deviceProp.warpSize`）和其余几个 shuffle 宏。

**说明**：

- [`WARP_SIZE`](#warp64) 在设备代码里是编译期常量：编给 GFX9 的那份机器码里是 64，编给 RDNA（游戏卡一代）的是 32；
- [`__shfl_xor_sync`](#shfl) 不在 hipify 的映射表里（v2.14.0 的 2390 个标识符中没有它）：CUDA 版要带一个参与线程的掩码，HIP 版没有这个参数，只能写成两个宏。

vLLM 的 `layernorm_kernels.cu` 用 `cub::BlockReduce` 做规约，hipcub 按平台处理了 warp 宽度，所以它不受这个影响；手写 warp 规约的 kernel 才要自己用 `WARP_SIZE`。

### 4. kernel 代码放在主仓库里还是外面

按「代码放在哪」把五个平台再分一次：

| 形态 | 平台类 | 引擎专属 kernel | 例子 |
|---|---|---|---|
| 全部在主仓库 | `vllm/platforms/` | `csrc/` | CUDA、ROCm（`csrc/rocm/`）、CPU（`csrc/cpu/`） |
| 平台类在主仓库，kernel 在外部包 | `vllm/platforms/` | 外部包 | XPU（`vllm_xpu_kernels`） |
| 全部在外部包 | 外部包 | 外部包 | TPU（`tpu-inference`）；所有 out-of-tree 插件 |

Table: 三种代码放置形态

**说明**：

- **越往下，主仓库要维护的代码越少**，硬件方的发版节奏越独立。代价是接口变了，外部包要跟着改；
- **同名算子可以来自不同的包**。XPU 的 RMSNorm 和 CUDA 共用一个 Python 函数，都调 `torch.ops._C.rms_norm`；CUDA 上这个名字由 vLLM 自己的扩展注册，XPU 上由 `vllm_xpu_kernels` 注册（按导入关系推断，未在 XPU 上核实），PyTorch 的分发键负责送到对的那一份；
- **每多一种硬件，就多一套钉版本的清单**。同一个 vLLM v0.35.0，CUDA 钉 PyTorch 2.14.0，XPU 钉 2.15.0，ROCm 镜像里是 AMD 自己编的 2.13.0。这类差别见[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

一块新卡接进来时，只能落在最后一行：平台类、kernel、通信、worker 都在插件包里。第三到第五章讲这一行怎样落地。

## 三、PyTorch 侧的接入：PrivateUse1

> **一块新卡要在 PyTorch 里先实现哪些算子，其余几千个算子怎么办？[^q3]**

vLLM 的模型代码最终调用的是 PyTorch 算子：`F.linear`、`F.silu`、`torch.empty`。新卡先要让 PyTorch 认识它，张量才能放上去。

### 1. 分发键：ROCm 借用 CUDA，XPU 在树内，新卡用 PrivateUse1

[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过，PyTorch 按张量带的分发键（DispatchKey）查表找实现。三种已有硬件拿到分发键的方式不同：

- ROCm 不要新键：ROCm 构建复用 `torch.cuda` 接口和 `cuda` 设备名，HIP kernel 注册在 `CUDA` 键上；
- XPU 有树内的专用键 `XPU`，`native_functions.yaml` 里有 `XPU:` 一类的分发条目，比如 `_fused_rms_norm` 的 `XPU: _fused_rms_norm_xpu`；
- 不在树内的设备共用预留的 `PrivateUse1`（`torchgen/model.py` 预留了 `PrivateUse1`、`PrivateUse2`、`PrivateUse3` 三个）。PyTorch v2.14.0 的加速器接入文档写的是：「理论上，之后所有新加速器都共用 `PrivateUse1`」。

可以把分发机制看成一张大表：一行是一个算子，一列是一种设备，格子里放这个设备上的实现。调用算子时，PyTorch 看张量在哪种设备上，去对应的格子里取。新卡刚来时，它那一列全是空的：

![分发表里新卡的那一列：装设备扩展之前与之后](/img/in-post/multi-hardware-ecosystems-and-compatibility-dispatch-row.svg)

以 PyTorch 自己的融合 RMSNorm 为例，它这一行在 `native_functions.yaml` 里是：

| 分发键 | `aten::_fused_rms_norm` 这一格里的实现 |
|---|---|
| `CUDA` | `_fused_rms_norm_cuda`（ROCm 构建也落在这一格） |
| `MPS` | `_fused_rms_norm_mps` |
| `XPU` | `_fused_rms_norm_xpu` |
| `PrivateUse1` | 空 |
| `CompositeImplicitAutograd` | `rms_norm_composite`：用 `pow`、`mean`、`rsqrt` 等原语拼出来的通用实现 |

Table: aten::_fused_rms_norm 在各分发键上的实现（PyTorch v2.14.0）

最后一行不属于哪种设备：它用基本运算拼出来，哪种设备都能用，前提是这些基本运算在那种设备上有实现。

`PrivateUse1` 可以改名。改成 `mycard` 之后，用户写 `x.to("mycard")`；缺实现时，报错里看到的也是 `from the 'mycard' backend`。

### 2. 一个 out-of-tree 设备扩展要注册的东西

PyTorch v2.14.0 在 `test/cpp_extensions/open_registration_extension/torch_openreg/` 下放了一个参考实现 OpenReg，`docs/source/accelerator/` 下的接入文档逐节引用它。按它的源码，一个设备扩展要注册这些东西：

| 类别 | 注册什么 | OpenReg 里的写法 |
|---|---|---|
| 设备运行时 | 设备与流的切换 | `C10_REGISTER_GUARD_IMPL(PrivateUse1, OpenRegGuardImpl)` |
| ^^ | 设备内存分配器 | `REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_allocator)` |
| ^^ | 设备钩子（初始化、随机数生成器等） | `at::RegisterPrivateUse1HooksInterface(new OpenRegHooksInterface())` |
| 算子 | ATen 算子在这块卡上的实现 | `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` |
| ^^ | 没实现的算子的兜底 | `TORCH_LIBRARY_IMPL(_, PrivateUse1, m)` 里 `m.fallback(...)` |
| ^^ | 按 stub 接入的内置算子 | `REGISTER_PRIVATEUSE1_DISPATCH(abs_stub, ...)` |
| Python 前端 | 设备名 | `torch.utils.rename_privateuse1_backend("openreg")` |
| ^^ | `torch.openreg` 模块 | `torch._register_device_module("openreg", ...)` |
| ^^ | `Tensor.openreg()`、`Module.openreg()` 等方法 | `torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)` |
| 分布式 | 进程组后端 | `torch.distributed.Backend.register_backend("occl", ..., devices=["openreg"])` |
| 自动加载 | `import torch` 时自动导入扩展 | `setup.py` 的 entry point 组 `torch.backends` |

Table: OpenReg 参考实现注册的内容（PyTorch v2.14.0）

最后一行是 PyTorch 侧的插件发现机制。`torch/__init__.py` 的末尾：

```python title="torch/__init__.py：_import_device_backends（v2.14.0，节选）"
def _import_device_backends() -> None:
    """
    Leverage the Python plugin mechanism to load out-of-the-tree device extensions.
    See this RFC: https://github.com/pytorch/pytorch/issues/122468
    """
    from importlib.metadata import entry_points

    group_name = "torch.backends"
    backend_extensions = entry_points(group=group_name)

    for backend_extension in backend_extensions:
        try:
            # !ref load +3
            # Load the extension
            entrypoint = backend_extension.load()
            # Call the entrypoint
            entrypoint()
        except Exception as err:
            raise RuntimeError(...) from err

# !ref autoload +1
if _is_device_backend_autoload_enabled():
    _import_device_backends()
```

节选省略了异常信息的文字和 `_is_device_backend_autoload_enabled` 的定义（读环境变量 `TORCH_DEVICE_BACKEND_AUTOLOAD`，默认 `"1"`）。

**说明**：

- [`backend_extension.load()`](#load) 导入扩展包，导入时执行的就是上表里那些注册；入口函数本身可以是空的，OpenReg 的 `_autoload` 就只有一行 `pass`；
- [默认开启](#autoload)：装了扩展包，`import torch` 之后 `torch.tensor(1, device="openreg")` 直接可用，用户代码不用 `import torch_openreg`；
- 加载失败抛 `RuntimeError`，整个 `import torch` 失败。一个坏掉的设备扩展会拖垮同一环境里的所有 PyTorch 程序，所以错误信息里提示了 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 这个关闭开关。

### 3. 最小算子集合与 CPU 回退

PyTorch 有几千个算子，接入文档 `docs/source/accelerator/operators.md` 的说法是「超过 3500 个（含变体）」。文档给新设备的建议是先实现一个最小集合，其余的靠回退：

| 算子 | 作用 |
|---|---|
| `empty.memory_format`、`empty_strided` | 在设备上分配未初始化的张量 |
| `as_strided`、`view`、`_reshape_alias` | 不分配内存的视图 |
| `resize_` | 原地改形状，容量不够时重新分配 |
| `_copy_from`、`_copy_from_and_resize` | 跨设备拷贝，`Tensor.copy_` 与 `.to()` 的底层 |
| `_local_scalar_dense` | `.item()` 的底层，把一个元素取回 CPU |
| `set_.source_Tensor`、`set_.source_Storage`、`set_.source_Storage_storage_offset` | 让张量指向另一块存储 |
| fallback | 其余算子退回 CPU 执行 |

Table: PrivateUse1 设备的最小算子集合（PyTorch v2.14.0 接入文档）

12 个算子管的都是「内存在哪、怎么搬」，没有一个做计算。计算交给最后一行的 fallback。OpenReg 用的是 PyTorch 现成的 `at::native::cpu_fallback`，做三步：

![CPU 回退走一遍：silu 可以，view 不行（4 个数）](/img/in-post/multi-hardware-ecosystems-and-compatibility-cpu-fallback.svg)

所以最小集合里要有 `view`、`as_strided` 这些视图算子：它们不能靠回退，设备扩展必须自己写。

在这块卡上调用一个 ATen 算子，Dispatcher 依次这样找实现：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：PrivateUse1 张量上的一次 ATen 调用怎样找到实现
flowchart TB
    S["<b>torch.ops.aten.X(mycard 张量)</b><br/>• 分发键是 PrivateUse1"]
    A{"设备扩展为 X 注册了<br/>PrivateUse1 实现吗"}
    K["<b>设备 kernel</b><br/>• 在卡上算"]
    C{"X 有 CompositeImplicitAutograd<br/>组合实现吗"}
    D["<b>拆成更小的 ATen 算子</b><br/>• 每个再从头查一遍"]
    F{"注册了 fallback 吗"}
    P["<b>cpu_fallback</b><br/>• 参数拷到 CPU<br/>• 跑 CPU kernel<br/>• 结果拷回设备"]
    E["<b>报错</b><br/>• 不支持这个设备"]
    S --> A
    A -- "是" --> K
    A -- "否" --> C
    C -- "是" --> D
    C -- "否" --> F
    D -- "逐个分发" --> S
    F -- "是" --> P
    F -- "否" --> E
```

**说明**：

- 组合实现是 PyTorch 自己的「参考实现」：`native_functions.yaml` 里 `_fused_rms_norm` 为 CUDA、MPS、XPU 注册了专用 kernel，另有 `CompositeImplicitAutograd: rms_norm_composite`。新卡上没注册专用 kernel，就走组合实现，拆成 `pow`、`mean`、`rsqrt` 等原语再分发；
- 视图算子落到 `cpu_fallback` 时，会告警或按参数报错；
- OpenReg 还演示了一种选择性回退：全局 fallback 里放一张黑名单，`aten::abs` 在名单里就直接报错，而不是悄悄退回 CPU。**回退要不要报错，PyTorch 把决定权交给了设备扩展**。

`cpu_fallback` 本身不打日志（视图算子除外），一个算子走了回退，结果照样对，只是慢。要知道哪些算子退回了 CPU，有两个办法：

```python title="检查 mycard 上哪些算子有设备实现、哪些走了回退（示意）"
import torch

for op in ["aten::addmm", "aten::mm", "aten::silu", "aten::mul", "aten::_fused_rms_norm"]:
    # !ref has-kernel
    has = torch._C._dispatch_has_kernel_for_dispatch_key(op, "PrivateUse1")
    print(op, has)

# !ref to-cpu +3
with torch.profiler.profile() as prof:
    model(x.to("mycard"))
print(prof.key_averages().table(sort_by="count"))
```

**说明**：

- [第一种](#has-kernel)是静态查表：`_dispatch_has_kernel_for_dispatch_key` 只看这一格有没有直接注册的实现，不算组合实现和全局 fallback。`_fused_rms_norm` 这一格是空的，返回 `False`，调用时会走组合实现；`torch._C._dispatch_dump_table("aten::_fused_rms_norm")` 能打出整行表，看每一格最后落到哪个 kernel；
- [第二种](#to-cpu)是跑一次看现场：`cpu_fallback` 拷贝参数时调用的是 ATen 算子 `at::_to_cpu`（`aten/src/ATen/native/CPUFallback.cpp`），profiler 表里出现 `aten::_to_cpu`，次数又和层数成比例，就是有每层都调用的算子退回了 CPU。

### 4. 编译器的设备接口

vLLM 默认用 `torch.compile` 编译模型的前向。编译分两段：[Dynamo](# "tip: torch.compile 的前端，在 Python 字节码层面追踪前向函数，把张量运算记录成一张 FX 图。") 把前向追踪成一张 [FX 图](# "tip: torch.fx 的计算图，每个节点是一次算子调用，如 aten.mul、aten.rsqrt。")，后端再把这张图编译成可执行的代码。默认后端 Inductor 先把图降低成循环级的中间表示，再按设备生成两样东西：kernel（GPU 上是 Triton，CPU 上是 C++），以及按顺序分配缓冲区、启动这些 kernel 的 wrapper 代码。

这两段都按设备名字符串查表，表里内置的键是 `cuda`、`xpu`、`cpu`、`mps`、`mtia`、`tpu` 这几个，`mycard` 不在里面：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：torch.compile 编译 mycard 上的模型时要查的设备登记表
flowchart TB
    B["<b>vLLM：compilation_config.backend</b><br/>• 没设时取 Platform.get_compile_backend()<br/>• 基类默认 &quot;inductor&quot;"]
    E["<b>EagerAdaptor</b><br/>• 图照原样执行<br/>• 每个算子按分发键走到 PrivateUse1 那一格"]
    P["<b>插件的 CompilerInterface</b><br/>• get_compile_backend() 返回的类名<br/>• 用什么编译器由插件决定"]
    I["<b>Inductor</b><br/>• 降低 FX 图、融合<br/>• 生成 kernel 与 wrapper"]
    T["<b>PyTorch v2.14.0 里按设备名查的三张表</b><br/>• device_interfaces：查设备、切设备、同步<br/>• device_codegens：生成 kernel 和调用它的代码<br/>• device_op_overrides_dict：设备守卫等代码模板"]
    B -- "eager" --> E
    B -- "inductor（默认）" --> I
    B -- "插件类名" --> P
    I -- "按设备名 mycard 查" --> T
```

**说明**：

- 走哪条路由 `backend` 这个字符串决定。没设时问平台类的 `get_compile_backend()`，默认是 `"inductor"`；填别的值，就当作插件自己的编译器类名去加载；
- **插件什么都不改时，`mycard` 一定走到 Inductor，然后因为查不到表而失败**。

三张表各回答一个问题，缺了各报各的错：

![编译时按设备名查的三张表：mycard 缺了会怎样](/img/in-post/multi-hardware-ecosystems-and-compatibility-compiler-tables.svg)

**说明**：

- 登记函数依次是 `register_interface_for_device`、`register_device_op_overrides`、`register_backend_for_device`；
- 后两张缺任何一张，生成代码时就会失败；第一张只在要查设备信息的地方才用到；
- 卡上如果已经有 Triton 后端，第三张表可以直接用现成的 `TritonScheduling`，Meta 的 MTIA 就是这样登记的；
- 参考实现 OpenReg 只登记了第一张，编译器用一个不生成 kernel 的演示后端代替。

`mycard` 有三种做法，对第五章那次 RMSNorm 调用的影响不同：

| mycard 做了什么 | vLLM 这边怎么配 | 一步前向里 RMSNorm 的样子 |
|---|---|---|
| 编译器的表一张都没登记 | `--enforce-eager`（vLLM 把编译模式设成 `NONE`，同时关掉图捕获），或把 `backend` 设成 `"eager"` | 不编译；参考实现是 8 个原语逐个执行，或走插件的手写 kernel |
| 写了自己的 `CompilerInterface` | 平台类覆盖 `get_compile_backend()`，返回这个类的全名 | 由插件的编译器决定，Inductor 的融合用不上 |
| 三张表都登记了 | 不用改，默认 `inductor` | 参考实现可以和前后的加残差、量化融成一个 kernel |

Table: mycard 接入编译器的三种做法

**说明**：

- 第一种是新卡最常见的起点，代价是失去所有编译期融合；用 `--enforce-eager` 时还没有图捕获，每个 kernel 都要从 CPU 单独启动一次；
- 第三种工作量最大：`Scheduling` 要能为这块卡生成 kernel，换来的是相邻算子能融成一个。**新卡有没有 Inductor 后端，决定了 RMSNorm 该默认用参考实现还是手写 kernel**，各差多少字节在第五章第 3 节算。

## 四、vLLM 侧的接入：out-of-tree 平台插件

> **vLLM 怎样在不改自己代码的情况下发现并加载一个新平台？[^q4]**

[《大模型推理系统揭秘（15）：硬件形态的扩展：Platform 与硬件插件》](/hardware-shapes-platform-and-plugins.html)讲过 `Platform` 抽象和 out-of-tree 插件的分工。这一章只看与算子有关的部分：插件怎样被找到、平台对象里哪些方法决定算子的选择、模型层留了哪些口子。

### 1. entry point 与 `current_platform` 的解析

vLLM 里到处在用的 `current_platform` 是一个惰性求值的模块属性，第一次被访问时才解析：

```python title="vllm/platforms/__init__.py：resolve_current_platform_cls_qualname（v0.35.0，节选）"
def resolve_current_platform_cls_qualname() -> str:
    ...
    # !ref load-group
    platform_plugins = load_plugins_by_group(PLATFORM_PLUGINS_GROUP)

    activated_plugins = []

    # !ref probe +5
    for name, func in chain(builtin_platform_plugins.items(), platform_plugins.items()):
        try:
            assert callable(func)
            platform_cls_qualname = func()
            if platform_cls_qualname is not None:
                activated_plugins.append(name)
        except Exception:
            # Built-in plugins handle their own expected failures, so anything
            # escaping from an out-of-tree plugin is likely a real bug.
            log = logger.debug if name in builtin_platform_plugins else logger.warning
            log("Platform plugin %s failed during detection.", name, exc_info=True)

    activated_builtin_plugins = list(
        set(activated_plugins) & set(builtin_platform_plugins.keys())
    )
    activated_oot_plugins = list(set(activated_plugins) & set(platform_plugins.keys()))

    # !ref rules +9
    if len(activated_oot_plugins) >= 2:
        raise RuntimeError(...)
    elif len(activated_oot_plugins) == 1:
        platform_cls_qualname = platform_plugins[activated_oot_plugins[0]]()
    elif len(activated_builtin_plugins) >= 2:
        raise RuntimeError(...)
    elif len(activated_builtin_plugins) == 1:
        platform_cls_qualname = builtin_platform_plugins[activated_builtin_plugins[0]]()
    else:
        platform_cls_qualname = "vllm.platforms.interface.UnspecifiedPlatform"
    return platform_cls_qualname
```

节选省略了开头对 `VLLM_TARGET_DEVICE=cpu` 的特判、激活后的日志和 `RuntimeError` 的文字。

**说明**：

- [第一步](#load-group)读 entry point 组 `vllm.platform_plugins`（`PLATFORM_PLUGINS_GROUP`），得到「插件名 → 探测函数」的字典；环境变量 `VLLM_PLUGINS` 可以限定只加载其中几个；
- [第二步](#probe)把五个内置探测函数和插件的探测函数**全部调用一遍**。探测函数在当前机器上找到了自己的硬件，就返回平台类的全限定名，否则返回 `None`；抛异常也当作没找到，插件抛的异常会连同堆栈打一条 WARNING。内置的 `cuda_platform_plugin` 用 NVML 数卡，`rocm_platform_plugin` 用 amdsmi，`tpu_platform_plugin` 看能不能导入 `libtpu`；
- [第三步](#rules)按规则裁决：**out-of-tree 插件优先于内置平台**，同时激活两个插件或两个内置平台都报错；一个都没有时落到 `UnspecifiedPlatform`。插件优先这一条让一块「既像 CUDA 又不是 CUDA」的卡可以用插件覆盖内置判断。

解析用到的数据结构与平台类层次：

![vLLM v0.35.0 解析 current_platform 的数据结构与 Platform 类层次](/img/in-post/multi-hardware-ecosystems-and-compatibility-platform-resolution.svg)

**说明**：

- 左边两个字典是探测的输入：内置的五项写死在 `vllm/platforms/__init__.py`，插件的那一项来自已安装包的元数据。图里假设机器上只有 `mycard`，五个内置探测都返回 `None`，`activated_plugins` 只有一项；
- 中间的全限定名经 `resolve_obj_by_qualname` 变成类，实例化后存进模块级变量 `_current_platform`，之后每次访问 `current_platform` 都返回这个对象；
- 右边是类层次。所有平台都继承 `Platform`，用 `_enum` 区分身份：五个内置平台各有一个 `PlatformEnum` 成员，所有插件共用 `PlatformEnum.OOT`。**框架代码判断「这是不是插件平台」只能靠 `is_out_of_tree()`，判断不出是哪一块卡**，这迫使框架把差异交给平台对象的方法，而不是写 `if 卡 == ...`。

`current_platform` 设计成惰性的，源码注释给了原因：插件要 `from vllm.platforms import Platform` 来继承它，如果导入 `vllm.platforms` 时就解析平台，插件还没加载，解析结果就错了。

> [!NOTE] Java 经验参照：ServiceLoader
>
> `vllm.platform_plugins` 这个 entry point 组，相当于 Java 的 `java.util.ServiceLoader`：插件包在自己的元数据里声明「我提供某个接口的实现」（Java 写在 `META-INF/services/` 下，Python 写在包的 `entry_points` 里），框架在运行时扫描类路径或已安装的包，找到它们，不需要在框架代码里写插件的名字。
>
> 对不上的地方有两处。第一，`ServiceLoader` 返回所有实现，由调用方挑；vLLM 先调用每个插件的探测函数，让插件自己回答「这台机器上我能不能用」。第二，`ServiceLoader` 加载出来的多个实现可以同时使用；`current_platform` 在一个进程里只有一个，两个插件同时激活就报错，解析完也不再变。

### 2. `Platform` 接口里必须覆盖的方法

`vllm/platforms/interface.py` 的 `Platform` 类有 103 个方法（含属性），绝大多数有默认实现。vLLM 的插件文档 `docs/design/plugin_system.md` 列出了插件至少要实现的几项，按与算子的关系分组：

| 分组 | 方法或属性 | 默认值 | 插件要做什么 |
|---|---|---|---|
| 身份 | `_enum` | 无 | 设为 `PlatformEnum.OOT` |
| ^^ | `device_type`、`device_name` | 无 | PyTorch 里的设备名（`rename_privateuse1_backend` 之后的名字）；`device_name` 一般与它相同 |
| ^^ | `dispatch_key` | `"CPU"` | 设为 `"PrivateUse1"`，vLLM 用 `direct_register_custom_op` 注册自己的算子时挂在这个键上 |
| 运行时 | `check_and_update_config` | 什么都不做 | 至少要把 `parallel_config.worker_cls` 设成插件的 worker 类 |
| ^^ | `get_device_communicator_cls` | `DeviceCommunicatorBase` | 返回插件的通信类；默认类直接调用 `torch.distributed` |
| 算子选择 | `get_attn_backend_cls` | 返回 `""` | 返回插件的 attention 后端类名，**没有默认可用的实现** |
| ^^ | `import_kernels` | 尝试导入 `vllm._C` | 导入插件自己的 C++ 扩展 |
| ^^ | `apply_config_platform_defaults` | 什么都不做 | 决定 `custom_ops` 等默认值：手写 kernel 默认开还是关 |
| ^^ | `get_compile_backend` | `"inductor"` | 没有 Inductor 后端时，返回插件自己的编译器 |

Table: 插件平台类要覆盖的 Platform 方法（vLLM v0.35.0）

表里没有「RMSNorm 用哪个 kernel」这样的方法：平台类只管身份、运行时和默认开关，单个算子的实现登记在下一节的几张表里。基类上还留着 `import_ir_kernels`、`get_default_ir_op_priority` 两个方法，属于已经弃用的 vLLM IR（见[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)），新插件不用覆盖。

### 3. Llama 用到的四个扩展点

模型文件里写的是 `RMSNorm(...)`、`RotaryEmbedding(...)` 这样的层。每一类层各有各的选择机制，每一种都给插件留了一个口子。跑一个 Llama 用得到四个；MoE、LoRA、线性注意力另有自己的入口，第六章第 5 节讲前两个，全部入口的清单在[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html#3-插件入口的完整清单)。

| 选择机制 | 管哪些层 | 插件的口子 | 不覆盖时插件平台上走哪 |
|---|---|---|---|
| `CustomOp` | RMSNorm、RoPE、`SiluAndMul`、量化等四十多个层 | 写子类、覆盖 `forward_oot`，用 `@RMSNorm.register_oot` 登记 | `forward_native` |
| `PluggableLayer` | 线性层、词嵌入、`LogitsProcessor`、MoE 的 `RoutedExperts` 等 | 写子类，用 `register_oot` 登记，整层替换 | 树内的层原样使用 |
| attention 后端 | 所有 attention 层 | `get_attn_backend_cls` 返回类名；`register_backend(AttentionBackendEnum.CUSTOM)` 登记 | 报错 |
| 低比特线性层 | 九种量化格式的 GEMM | `register_linear_kernel(cls, PlatformEnum.OOT, kernel_type)` | 报错（第六章第 3 节） |

Table: Llama 用到的四种选择机制与插件的口子

前两种都在 `vllm/model_executor/custom_op.py` 里，差别在换掉多少：

![CustomOp 只换计算那一步，PluggableLayer 可以换整层](/img/in-post/multi-hardware-ecosystems-and-compatibility-replace-scope.svg)

**说明**：线性层用第二种，因为换了硬件，权重怎么切、怎么加载往往也要跟着变。

RMSNorm 用的是 `CustomOp`。它的两处 OOT 逻辑在源码里是这样的：

```python title="vllm/model_executor/custom_op.py：CustomOp 的 OOT 分支（v0.35.0，节选）"
class CustomOp(nn.Module):
    def __new__(cls, *args, **kwargs):
        op_name = cls.__name__
        # !ref oot-new +3
        if op_name not in op_registry_oot:
            op_cls_to_instantiate = cls
        else:
            op_cls_to_instantiate = op_registry_oot[op_name]
        return super().__new__(op_cls_to_instantiate)

    def forward_oot(self, *args, **kwargs):
        # !ref oot-default +2
        # By default, we assume that OOT ops are compatible with the
        # PyTorch-native implementation.
        return self.forward_native(*args, **kwargs)

    def dispatch_forward(self, compile_native: bool):
        ...
        # !ref oot-enabled +3
        enabled = self._enforce_enable or self.enabled()
        ...
        if not enabled:
            return self.maybe_compile(self.forward_native, enable=compile_native)

        if current_platform.is_rocm():
            return self.forward_hip
        ...
        # !ref oot-dispatch +1
        elif current_platform.is_out_of_tree():
            return self.forward_oot
        else:
            return self.forward_cuda
```

节选省略了 `__new__` 里的异常处理与日志、`dispatch_forward` 里 CPU、TPU、XPU 的分支和开关计数。

**说明**：

- [整类替换](#oot-new)：插件用 `@RotaryEmbedding.register_oot` 装饰一个子类，它就按父类的类名登记进 `op_registry_oot`。以后模型代码写 `RotaryEmbedding(...)`，构造出来的其实是插件的子类，**模型代码一行不改**。vLLM 自带的测试插件 `tests/plugins/vllm_add_dummy_platform` 就是这样换的；
- [默认等于参考实现](#oot-default)：插件什么都不登记时，插件平台上所有 `CustomOp` 都走 `forward_native`；
- [开关先于平台](#oot-enabled)：这个层在 `compilation_config.custom_ops` 里是关着的，就直接返回 `forward_native`，**轮不到 `forward_oot`**。开关的默认值和写法见第五章第 3 节；
- [插件平台只有一个分支](#oot-dispatch)：所有插件共用 `forward_oot`。两块不同的新卡想在同一个 `CustomOp` 上走不同实现，只能各自用 `register_oot` 换类，不能指望框架为它们各开一个 `forward_xxx`。

## 五、贯穿例子：让 Llama 的 RMSNorm 与 attention 在新卡上跑起来

> **新卡上的 RMSNorm 默认走哪个实现，换成自己的 kernel 要做哪两件事？[^q5]**

现在把前两章落到 `mycard` 上。目标很小：一个不量化、单卡（不开张量并行）的 Llama，让 RMSNorm 用新卡的 kernel、attention 用新卡的后端，其余算子先能跑。下面的代码都是示意，包名、类名是虚构的，用到的 vLLM 与 PyTorch 接口都是 v0.35.0 / v2.14.0 源码里的真名。

### 1. 插件包的骨架

一个插件分发包里放三个 entry point，一个给 PyTorch，两个给 vLLM：

```toml title="pyproject.toml：新卡插件包的三个 entry point（示意）"
[project.entry-points."torch.backends"]
torch_mycard = "torch_mycard:_autoload"

[project.entry-points."vllm.platform_plugins"]
mycard = "mycard_vllm:register"

[project.entry-points."vllm.general_plugins"]
mycard_ops = "mycard_vllm:register_ops"
```

三个入口各做一件事：

- `torch_mycard:_autoload`：第三章的设备扩展，完成 `PrivateUse1` 的各项注册，把设备改名为 `mycard`；
- `mycard_vllm:register`：vLLM 的探测函数，机器上找得到卡就返回平台类名，找不到返回 `None`；
- `mycard_vllm:register_ops`：只有一行 `import mycard_vllm.ops`，把插件的算子登记进 vLLM 的表，第 3 节给出这个模块。

平台类覆盖第四章表里的那几项：

```python title="mycard_vllm/platform.py：新卡的平台类（示意）"
from vllm.platforms.interface import Platform, PlatformEnum


class MyCardPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "mycard"
    device_type = "mycard"
    dispatch_key = "PrivateUse1"
    dist_backend = "mccl"

    @classmethod
    def check_and_update_config(cls, vllm_config) -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "mycard_vllm.worker.MyCardWorker"

    @classmethod
    def import_kernels(cls) -> None:
        import mycard_vllm._C  # noqa: F401  注册 torch.ops._mycard.*

    @classmethod
    # !ref attn +1
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
        return "mycard_vllm.attention.MyCardAttentionBackend"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "mycard_vllm.communicator.MyCardCommunicator"
```

示意代码省略了类型注解、worker 类、通信类和 attention 后端本身的实现。

**说明**：

- `dist_backend = "mccl"` 假设设备扩展像 OpenReg 一样向 `torch.distributed` 注册了一个名为 `mccl` 的进程组后端；
- RMSNorm 不出现在平台类里：它登记在 `mycard_vllm.ops`，平台类不用知道有哪些算子；
- [`get_attn_backend_cls`](#attn) 不看参数，直接返回插件的后端类名，第 4 节讲这个类要实现什么。

### 2. 启动时插件的方法依次被调用

这些方法不是同时生效的。按 vLLM v0.35.0 的启动顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：启动 vLLM 时 mycard 插件的方法依次被调用
flowchart TB
    T["<b>import torch</b><br/>• torch.backends 组：导入 torch_mycard<br/>• PrivateUse1 改名为 mycard"]
    P["<b>第一次访问 current_platform</b><br/>• 探测：只有 mycard 返回类名<br/>• 实例化 MyCardPlatform"]
    V["<b>VllmConfig.__post_init__</b><br/>• 先调 apply_config_platform_defaults<br/>• custom_ops 没写时：Inductor 编译填 none，否则 all<br/>• 最后 check_and_update_config：设 worker_cls"]
    W["<b>worker 进程：WorkerWrapperBase.init_worker</b><br/>• load_general_plugins → register_ops<br/>• MyCardRMSNorm 写进 op_registry_oot"]
    M["<b>构造模型</b><br/>• RMSNorm(...) 换成 MyCardRMSNorm<br/>• 开关开着：_forward_method = forward_oot<br/>• Attention 层 → get_attn_backend_cls"]
    R["<b>每一步前向</b><br/>• RMSNorm：直接调选好的 _forward_method<br/>• attention：MyCardAttentionBackend 的 impl"]
    T -- "vllm 导入时访问平台" --> P
    P -- "解析配置" --> V
    V -- "按 worker_cls 起进程" --> W
    W -- "加载权重前" --> M
    M -- "开始服务" --> R
```

**说明**：

- 图中第三步有先后：先调 `apply_config_platform_defaults`，再填 `custom_ops` 的默认值，最后才调 `check_and_update_config`。所以插件要改编译方式，得放在前一个方法里；放在后一个里，`custom_ops` 已经按旧设置填好了；
- 选择发生在**构造模型时**，不是每次前向时：`CustomOp.__init__` 把选中的方法存进 `_forward_method`，之后每步前向直接调它。所以登记必须早于构造模型，worker 进程里先跑 `load_general_plugins` 就是为了这个；
- 主进程和每个 worker 进程都会加载一遍插件，vLLM 的插件文档要求入口函数可以重复执行。把登记写在模块顶层，重复 `import` 不会登记两次。

### 3. RMSNorm：登记插件的子类，确认开关打开

要做两件事：把 `RMSNorm` 换成插件的子类，再确认这个子类的开关是开着的。

#### 3.1 写子类并登记

```python title="mycard_vllm/ops.py：用新卡的 kernel 实现 RMSNorm（示意）"
import torch

from vllm.model_executor.layers.layernorm import RMSNorm


# !ref mc-reg +1
@RMSNorm.register_oot
class MyCardRMSNorm(RMSNorm):
    def forward_oot(self, x, residual=None):
        # !ref mc-guard +4
        if self.variance_size_override is not None or x.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return self.forward_native(x, residual)
        if residual is not None:
            x = x + residual
        # !ref mc-call +2
        out = torch.empty_like(x)
        weight = self.weight if self.has_weight else None
        torch.ops._mycard.rms_norm(out, x, weight, self.variance_epsilon)
        return out if residual is None else (out, x)
```

**说明**：

- [登记](#mc-reg)之后，`llama.py` 里的 `RMSNorm(4096)` 构造出来的就是 `MyCardRMSNorm`，模型文件一个字都不改。权重的创建和加载都继承自父类；
- [支持范围](#mc-guard)写在函数开头：kernel 不支持的参数或 dtype 退回 `forward_native`，保证结果总是对的；
- [最后三行](#mc-call)分配输出、调用设备扩展注册的 kernel。带残差时先加后归一化，返回「输出、新残差」两个张量，和父类的约定一致；加残差与归一化写成一个融合 kernel 还能再少一遍读写，这里从略；
- 登记按**类名**匹配。`GemmaRMSNorm`、`LayerNorm` 是另外的类，要各自登记；`RMSNorm` 的子类构造时查的是子类自己的名字，也不会被换掉。

真实的插件就是这个写法：vllm-ascend 的 `AscendRMSNorm` 继承 `RMSNorm`，`forward_oot` 里调用 `torch_npu.npu_rms_norm`，带残差时调用融合好的 `npu_add_rms_norm`。

#### 3.2 把 kernel 注册到 PrivateUse1 上

`torch.ops._mycard.rms_norm` 本身要在 C++ 里定义和注册，写法照抄 vLLM 给 `_C.rms_norm` 的 schema 和 OpenReg 注册自定义算子 `custom_abs` 的方式：

```cpp title="mycard_vllm/csrc/bindings.cpp：定义 _mycard::rms_norm 并挂到 PrivateUse1 上（示意）"
// !ref mc-def +3
TORCH_LIBRARY(_mycard, m) {
  m.def("rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon)"
        " -> ()");
}

// !ref mc-impl +2
TORCH_LIBRARY_IMPL(_mycard, PrivateUse1, m) {
  m.impl("rms_norm", &mycard::rms_norm);
}
```

**说明**：

- [schema](#mc-def) 与 vLLM `csrc/torch_bindings.cpp` 里 `_C.rms_norm` 的一样：`Tensor! result` 表示调用方分配、算子原地写，返回空；
- [实现](#mc-impl)只挂在 `PrivateUse1` 上。调用时传进来的是 mycard 张量，Dispatcher 按 `PrivateUse1` 查到它；传 CPU 张量进来，这一格之外没有实现，会走第三章的全局 fallback 或报错。

#### 3.3 和 CUDA、ROCm、XPU 走的路对照

把四个平台上的 RMSNorm 从层的入口一路追到 kernel 源码，差别都落在下面几格：

![同一个 rms_norm 在四个平台上从层到 kernel 的路径](/img/in-post/multi-hardware-ecosystems-and-compatibility-rms-paths.svg)

**说明**：

- 图里取「不开编译、走手写 kernel」的情况。CUDA 与 ROCm 两列从 ③ 到 ⑦ 几乎一样：同一个算子名、同一个分发键、同一个扩展、同一份 `.cu`，差别只在 ⑥ 编译多了一步 hipify，以及两处红格：Python 侧的 2 维 reshape、设备侧 64 线程的 wavefront；
- XPU 一列的 Python 函数是共用的，调用的名字也是 `_C.rms_norm`，但 ③ 以下全部换成外部包 `vllm_xpu_kernels` 的东西。**名字相同、实现来自另一个包**，靠的是 PyTorch 的分发键把调用送到 `XPU` 那一格；
- mycard 一列从 ② 开始就是插件自己的，树内只提供了 `forward_oot` 这个入口。

#### 3.4 确认开关打开

登记了不等于会走到。`CustomOp` 有一个总开关 `compilation_config.custom_ops`：`"all"` 默认全开，`"none"` 默认全关，`"+名字"`、`"-名字"` 单独开关某一个。关着的 `CustomOp` 走 `forward_native`，好让编译器把它和前后的算子融合。部署者不写时，vLLM 自己填：用 Inductor 编译就填 `"none"`，其他情况填 `"all"`。

![插件的 RMSNorm 怎样被换上、怎样被打开](/img/in-post/multi-hardware-ecosystems-and-compatibility-custom-ops-switch.svg)

**说明**：

- 图里四行是把 v0.35.0 的 `CustomOp` 源码取出来、配上桩模块跑出来的结果；
- **第三行写错了也不报错**：树内 `RMSNorm` 登记的名字是 `rms_norm`，但 `register_oot` 把子类的 `name` 改成了类名 `RMSNorm`。插件平台上要写 `"+RMSNorm"`；写 `"+rms_norm"` 时，日志里只有一条警告 `Op 'rms_norm' not present in model, enabling with '+rms_norm' has no effect`；
- 平台类想替部署者决定，就在 `apply_config_platform_defaults` 里调 `compilation_config.enable_custom_op_by_default("RMSNorm")`。vllm-ascend 在支持自动开启的硬件上更直接，部署者没写总开关时把 `"all"` 放到 `custom_ops` 最前面。

#### 3.5 该不该默认开：看新卡有没有 Inductor 后端

用[《算子的实现路线》](/operator-implementation-routes.html)量过的字节数比较（每个元素的显存读写量，bf16）。没有 Inductor 后端时，手写 kernel 是唯一能减少读写的办法；有的话，融合能把相邻的几步一起省掉。

**例 1：mycard 没有 Inductor 后端。**

1. 编译路径走不通，部署只能 `--enforce-eager`，`custom_ops` 自动填 `"all"`，`MyCardRMSNorm` 直接生效；
2. 关掉它会怎样：参考实现的 8 个原语逐个在卡上跑，每元素读写 36 字节，手写 kernel 只要 4 字节，相差约 9 倍；原语里哪个没有 `PrivateUse1` 实现，还会退回 CPU；
3. 结论：什么都不用配，默认就是对的。

**例 2：mycard 有 Inductor 后端。**

1. 开编译时 `custom_ops` 自动填 `"none"`，走参考实现。以 FP8 量化模型里的「加残差 + RMSNorm + 静态 FP8 量化」三步为例，Inductor 把三步融成一个 kernel，每元素 7 字节；
2. 强行打开手写 kernel 会怎样：它对 Inductor 是不透明调用，融合在它后面断开，变成两个 kernel、11 字节；
3. 结论：默认值也是对的。只有实测手写 kernel 更快时，才在平台类里 `enable_custom_op_by_default("RMSNorm")`。

| 新卡的情况 | `custom_ops` | 一次 bf16 的 RMSNorm 调用 |
|---|---|---|
| 没登记子类 | 任意 | 参考实现的 8 个原语，逐个在卡上执行或退回 CPU |
| 登记了，`--enforce-eager` | `all`（自动） | `torch.ops._mycard.rms_norm` |
| 登记了，用 Inductor 编译 | `none`（自动） | 参考实现，与前后的算子融合 |
| 登记了，模型传了 `var_hidden_size` | `all` | `forward_oot` 开头退回参考实现 |

Table: mycard 平台上 RMSNorm 实际走到的实现

**同一个算子在不同平台上的默认选择可以相反。** CUDA 开编译时，RMSNorm 默认走参考实现，让 Inductor 去融合；ROCm 打开 AITER 并启用 CUDA Graph 时，却优先用 AITER 手写的，因为它在那种情况下最快（`rocm.py` 的注释）。这个决定属于平台，不属于算子契约。

### 4. attention：返回自己的 AttentionBackend

attention 没有参考实现可退。选择器 `_cached_get_attn_backend` 拿到平台返回的类名，空字符串就抛 `ValueError`。插件要提供一个 `AttentionBackend` 子类（`vllm/v1/attention/backend.py`），三个抽象方法必须实现：

| 方法 | 返回什么 | 为什么需要 |
|---|---|---|
| `get_name` | 后端名 | 日志与配置 |
| `get_impl_cls` | `AttentionImpl` 子类，`forward` 里调用设备的 attention kernel | 真正的计算 |
| `get_builder_cls` | `AttentionMetadataBuilder` 子类，每一步把调度结果翻译成 kernel 要的元数据 | 每个 kernel 要的元数据不同（块表、序列长度、分段信息） |

Table: AttentionBackend 必须实现的三个方法

三个方法只返回名字和类，做事的是返回的那几个类。一步里它们这样配合：

![mycard 的 attention 后端在一步里怎样配合](/img/in-post/multi-hardware-ecosystems-and-compatibility-attention-step.svg)

**说明**：

- ①② 每步各一次，③④ 每层一次。32 层的 Llama 一步调 32 次 `forward`，元数据只建一次；
- ① 对所有后端都一样：行从哪里起、每个请求有多长、KV 在哪几块、新的 K、V 写到哪个槽；
- ② 是插件要写的翻译：vLLM 按请求给，这个例子里的 kernel 要按行给，就展开一遍。kernel 能直接吃按请求的格式时，这一步只是换个名字；
- ③ 先把新的 K、V 按 `slot_mapping` 写进缓存，再调 kernel 去读，所以 KV cache 的写入也由插件负责。

接口之外还有两处，漏了不会在加载时报错：

- **支持什么，要插件自己检查**。后端可以声明自己支持哪些 head 大小、数据类型、块大小（`supports_head_size`、`supports_dtype` 等）。内置平台会先按声明过滤候选；插件平台直接返回类名，跳过了这一步。所以插件要在 `check_and_update_config` 里拒绝不支持的配置，否则要到第一次前向才出错；
- **编译器看不看得见 attention 内部**，由 `Platform.opaque_attention_op` 决定。内置平台都返回 `True`：attention 包成一个自定义算子，编译器只看见一个节点。插件平台默认 `False`：编译器会追踪进去。改成 `True` 时，这个自定义算子挂在平台的 `dispatch_key` 上，这也是它要设成 `"PrivateUse1"` 的原因之一。

### 5. 线性层、RoPE、激活与 all-reduce

RMSNorm 和 attention 之外，Llama 一层还有六个算子。插件什么都不写时，它们在新卡上这样执行：

| 算子 | vLLM 里的选择 | 新卡上默认走哪 | 落到 PyTorch 的哪一层 |
|---|---|---|---|
| QKV、O、gate_up、down 四个投影 | `dispatch_unquantized_gemm` 对 CUDA、ROCm、CPU 之外的平台返回 `default_unquantized_gemm` | `F.linear` | `aten::addmm` / `aten::mm` 的 `PrivateUse1` 实现，没有就退回 CPU |
| RoPE | `CustomOp`：`forward_oot` → `forward_native` | PyTorch 原语组合 | 切片、乘、加、拼接，逐个分发 |
| `SiluAndMul` | `CustomOp`：`forward_oot` → `forward_native` | `F.silu(x[..., :d]) * x[..., d:]` | `aten::silu`、`aten::mul` |
| KV cache 写入 | attention 后端的 impl | 插件的后端 | 插件自己的 kernel |
| all-reduce（张量并行时） | `get_device_communicator_cls` | 默认 `DeviceCommunicatorBase` | `torch.distributed.all_reduce`，用设备扩展注册的进程组后端 |
| 采样 | `apply_top_k_top_p` 先看装没装 Triton | 没有 Triton 时走 `apply_top_k_top_p_pytorch` | `aten::sort`、`softmax`、`cumsum`、`scatter_` |

Table: 插件不写时 Llama 其余算子在新卡上的去向

**这六个算子都能跑，前提是第三章的设备扩展实现了足够多的 ATen 算子**；缺的那些不会报错，只会悄悄退回 CPU。所以新卡接入时，12 个最小算子之后要优先补的是 `addmm`、`mm`、`silu`、`mul` 这些 Llama 每一步都要调几十次的。

想换成自己的 kernel，各类算子的登记写法见《算子开发》：[低比特线性层](/low-bit-linear-layer-operators.html#4-登记并让它被选中)、[attention 后端](/attention-backends-selection-and-integration.html#1-登记attentionbackendenum-与-register_backend)、[MoE 的专家实现](/moe-layer-operators-selection-and-integration.html#5-不改-vllm-仓库三个插件入口)、[all-reduce](/communication-operators-all-reduce-and-overlap.html#3-不改-vllm-仓库换掉整个-communicator)。

### 6. 插件里写了什么、没碰什么

把第五章写过的东西归一下类，就是本文第一个核心问题的答案：

| 落在插件里 | 位置 |
|---|---|
| 设备运行时与 ATen 算子、CPU 回退的黑名单、进程组后端 | `torch_mycard`（`torch.backends` 组） |
| 平台身份、worker、通信类、默认开关 | `MyCardPlatform`（`vllm.platform_plugins` 组） |
| RMSNorm 等层的子类 | `register_oot`，在 `mycard_vllm.ops`（`vllm.general_plugins` 组） |
| attention 后端与 KV cache 布局 | `get_attn_backend_cls` 返回的类 |
| 低比特线性层 kernel | `register_linear_kernel` |

Table: mycard 接入时落在插件里的工作

没碰的：`layernorm.py` 里的 `RMSNorm` 和它的参考实现、`llama.py` 和所有模型文件、调度器与 KV cache 管理、其他平台的平台类。**一个新平台要改模型代码才能跑起来，说明那个算子的选择层没有分出来**；这时该补的是选择层的扩展点，而不是在模型里加一个 `if`。

这些工作最后都落成几张表里的几格。启动完成后，PyTorch 与 vLLM 里被插件写过的登记簿是这样的：

![mycard 插件写进 PyTorch 与 vLLM 的登记簿](/img/in-post/multi-hardware-ecosystems-and-compatibility-registries.svg)

**说明**：

- 上半部分在 `import torch` 时写好：
  - ① 设备扩展实现了的 ATen 算子。`aten::_fused_rms_norm` 那一格没人写（红色虚线），调用时走组合实现；
  - ② 兜底表，对所有命名空间的算子都生效，`vllm::`、`_mycard::` 下的自定义算子也会被它接住；
  - ③ 第 3 节的 `_mycard::rms_norm`；
- 下半部分在 worker 加载插件时写好。④ 让 `op_registry_oot` 多出 `"RMSNorm"` 一项，没登记的 `RotaryEmbedding` 仍用树内的类；⑤ 把 attention 后端登记到 `CUSTOM` 这个空位，`--attention-backend` 就能按名字选它（平台类直接返回类名时可以不登记）；
- ⑥ 是低比特格式的例子：`_POSSIBLE_NVFP4_KERNELS` 按 `PlatformEnum` 分键，插件没登记之前，`OOT` 这一键根本不存在，选择函数取到空表就报错（第六章第 3 节）。**插件做的每件事，都能在这几张表里找到对应的一格**；排查「为什么没走我的 kernel」，也就是逐格去看这几张表。

### 7. 验收：mycard 的 RMSNorm 算得对、而且真被选中

kernel 写完、登记好，还要证明三件事：

1. 登记对了：构造 `RMSNorm` 得到的是 `MyCardRMSNorm`；
2. 真被选中：`_forward_method` 是 `forward_oot`，没有退回参考实现或 CPU；
3. 算得对：同样的输入，`forward_oot` 与 `forward_native` 的结果差在容忍度以内。

vLLM 树内也有 RMSNorm 的测试 `tests/kernels/ir/test_layernorm.py`，**但它在插件平台上不会替你测**：测试带着 `skipif(not IS_GPGPU_DEVICE)`，在 mycard 上跳过，`pytest -rs` 会列出原因「Currently only kernels on CUDA, ROCm and XPU」。插件要写自己的一份，输入形状和容忍度照抄它：

```python title="mycard_vllm/tests/test_rms_norm.py：RMSNorm 的验收测试（示意）"
import pytest
import torch

from mycard_vllm.ops import MyCardRMSNorm
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import RMSNorm

TOL = {
    torch.float16: {"atol": 1e-2, "rtol": 2e-3},
    torch.bfloat16: {"atol": 1e-3, "rtol": 1.6e-2},
}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n_tokens", [1, 8, 17, 32, 512, 2048])
@pytest.mark.parametrize("hidden_size", [2048, 4096, 5120, 7168, 8192])
def test_mycard_matches_native(dtype, n_tokens, hidden_size):
    # !ref acc-cfg +1
    config = VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))
    with set_current_vllm_config(config):
        layer = RMSNorm(hidden_size, dtype=dtype).to("mycard")
    # !ref acc-sel +1
    assert type(layer) is MyCardRMSNorm
    assert layer._forward_method == layer.forward_oot

    layer.weight.data.normal_()
    x = torch.randn(n_tokens, hidden_size, dtype=dtype, device="mycard")
    # !ref acc-tol
    torch.testing.assert_close(layer(x), layer.forward_native(x), **TOL[dtype])
```

**说明**：

- [配置](#acc-cfg)里写明 `custom_ops=["all"]`。直接用 `VllmConfig()` 时默认开 Inductor 编译，`custom_ops` 会填成 `"none"`，下面第二条断言就会失败；
- [两条断言](#acc-sel)依次检查登记和选中。**没有第二条，测试会拿参考实现和自己比，永远通过**；
- [容忍度](#acc-tol)取自 `vllm/ir/` 下 RMSNorm 契约里的数。形状里 17 这种不整齐的行数专门用来测边界。示意只测了不带残差的调用，带残差的要再写一份。

「算得对」的标准有多宽？**舍入顺序不同造成的一两格差别算通过**：参考实现先舍入再乘 weight，kernel 在 fp32 里连乘、最后舍入一次，结果会差 bf16 的一格，容忍度允许大约四格。逐步的数在[《无状态小算子》的「两个都对的实现差一格」](/stateless-operators-rmsnorm-activation-and-rope.html#3-两个都对的实现差一格)。

过不了的是这一种：从别的平台移植来的 kernel 把平方和直接在 bf16 里累加。

![bf16 里累加平方和：加到 256 就不再增加](/img/in-post/multi-hardware-ecosystems-and-compatibility-bf16-accumulate.svg)

一行 4096 个 1，正确的输出是 1，这个 kernel 输出 4。在一台 Intel Mac、PyTorch 2.2.2（CPU）上用 `assert_close` 按 bf16 的容忍度比较这两行：

```text
Tensor-likes are not close!

Mismatched elements: 4096 / 4096 (100.0%)
Greatest absolute difference: 3.0 at index (0,) (up to 0.001 allowed)
```

差 3.0 对允许的约 0.017（$$10^{-3} + 1.6 \times 10^{-2} \times 1$$），**累加精度错了是成倍的误差，容忍度挡得住**。这也是 hidden 要测到 4096 以上的原因：hidden 取 8、16 这种小值时平方和还没到 256，bf16 累加的 kernel 也能过。

单元测试过了，还要在整机上确认「真被选中」：

- 用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，看构造完模型打的那条 `enabled custom ops: Counter({...})`，里面应该有 `RMSNorm`，Llama-3-8B 的计数是 65（每层 2 个、32 层，加最后 1 个）。它要是出现在 `disabled custom ops` 里，就是开关没开；
- 跑几步 decode 抓 profiler，表里应该有和层数成比例的 `_mycard::rms_norm`，而不是 `aten::pow`、`aten::rsqrt` 这些参考实现的原语，也不该有 `aten::_to_cpu`。

### 8. 跑不起来或跑得慢时怎么查

日志里没有 `Platform plugin mycard is activated`，说明 vLLM 没找到插件；有，问题就在后面几步。最常碰到的是这四种：

| 现象 | 查什么 | 怎么改 |
|---|---|---|
| vLLM 没认出 mycard | 日志里有没有 `Failed to load plugin mycard`（导入失败）或 `failed during detection`（探测函数出错） | 按日志修；设了 `VLLM_PLUGINS` 时看名单里有没有 `mycard` |
| `Invalid attention backend for mycard` | `get_attn_backend_cls` 覆盖了没有 | 返回插件的后端类名 |
| 自己的 RMSNorm kernel 没被用上 | DEBUG 日志：没有 `Instantiating custom op: RMSNorm`，是没登记上；在 `disabled custom ops` 里，是开关没开 | 前者把 `mycard_ops` 加进 `VLLM_PLUGINS`；后者写 `+RMSNorm`，不是 `+rms_norm` |
| 能跑但很慢 | profiler 里有和层数成比例的 `aten::_to_cpu` | 热路径上的算子退回了 CPU，补设备 kernel |

Table: mycard 接入时最常碰到的四种情况

**后两种不报错，只在 DEBUG 日志或 profiler 里留下痕迹。** 所以第 7 节把「真被选中」列为验收的一项。全部症状见[附录](#十附录mycard-接入的症状定位与修法)。

## 六、覆盖矩阵与回退

> **新卡缺算子时有哪几条回退路径，各付出什么代价？[^q6]**

第五章让两个算子跑通了。一个平台到底支持到什么程度，要用矩阵看：平台 × 能力、平台 × 实现、格式 × 平台。

### 1. 平台 × 能力：`Platform` 子类覆盖的方法

`CudaPlatformBase`、`RocmPlatform`、`XPUPlatform`、`CpuPlatform` 四个类体里分别定义了 40、46、36、24 个方法。与算子有关的几项：

| 方法 | CUDA | ROCm | XPU | CPU | 插件平台的默认值 |
|---|---|---|---|---|---|
| `dist_backend` | `nccl` | `nccl`（加载 RCCL） | `xccl` | `gloo` | `""` |
| `get_attn_backend_cls` | 按 compute capability 排五个候选 | 按 AITER 开关排候选，最前面是 `ROCM_ATTN` | `FLASH_ATTN`，fp32 等退到 `TRITON_ATTN` | `CPU_ATTN` | `""`：报错 |
| `use_custom_allreduce` | `True` | gfx94、gfx95 上 `True` | `False` | `False` | `False` |
| `support_static_graph_mode`（图捕获） | `True` | `True` | `True` | `False` | `False` |
| `supports_fp8` | compute capability ≥ 8.9 | CDNA 或 RDNA | `True` | `False` | `False` |
| `fp8_dtype` | `float8_e4m3fn` | gfx94 上 `float8_e4m3fnuz`，其余 `float8_e4m3fn` | `float8_e4m3fn` | `float8_e4m3fn`（默认） | `float8_e4m3fn` |
| `get_device_communicator_cls` | `CudaCommunicator` | `CudaCommunicator` | `XpuCommunicator` | `CpuCommunicator` | `DeviceCommunicatorBase` |
| `get_punica_wrapper`（LoRA） | GPU 版 | GPU 版 | XPU 版或 GPU 版 | CPU 版 | 抛 `NotImplementedError` |

Table: 平台 × 能力：各 Platform 子类在算子相关方法上的取值（vLLM v0.35.0）

**说明**：

- ROCm 与 CUDA 共用 `CudaCommunicator`、`PunicaWrapperGPU`、`CUDAGraphWrapper`：接口对齐的生态，框架里能直接复用大段代码；
- 最后一列是插件平台什么都不覆盖时拿到的东西。**能力默认全关、选择默认走参考实现、没有参考实现的地方报错**：图捕获、FP8、custom all-reduce 默认不可用，LoRA 和 attention 不覆盖就不能用；
- `fp8_dtype` 一行是格式差异进入平台对象的例子：gfx94（MI300 一代）原生支持的是 [FNUZ](# "tip: Finite, No negative zero, Unsigned zero 的缩写：FP8 的另一种编码，没有负零和无穷，指数偏置也与 OCP 标准的 e4m3fn 不同。") 编码的 FP8，权重加载、量化 kernel 都要按平台给的类型走。

### 2. 平台 × 实现：同一个算子在各平台上的候选

把 Llama 一层用到的四类算子按平台列出候选，并按来源着色：

![平台 × 实现：Llama 一层的四类算子在五个平台上的候选（vLLM v0.35.0）](/img/in-post/multi-hardware-ecosystems-and-compatibility-provider-matrix.svg)

**说明**：

- 每格从上到下是选择顺序。除 attention 外，最后一项是兜底；attention 的兜底是 `TRITON_ATTN`，普通的 KV cache 不会再往下走，`TURBOQUANT` 一类只接各自的压缩 KV cache 格式；
- rms_norm 一列取的是默认开编译的情况：多数平台只有参考实现 `native`，ROCm 打开 AITER 开关后把 `aiter` 排在前面。不开编译时，CUDA、ROCm、XPU 都改走手写的 C++ kernel；
- 颜色是来源。**mycard 一行只有两种颜色：插件自己写的，和 PyTorch 或参考实现兜底的**；
- all-reduce 一列只画了每个平台的主路径，CUDA 上还有别的选择（见[《推理侧算子》](/inference-side-operators.html)）；
- attention 一列只有新卡没有兜底：别的平台最后都有一个 Triton 或 CPU 实现，新卡的插件后端失败就没有下一个。如果设备方把 Triton 编译器移植过来了，插件也可以返回 `TRITON_ATTN`。

### 3. 格式 × 平台：低比特线性层的九张候选表

量化模型还多一个问题：这种格式，这块卡会不会算？同一个 NVFP4 线性层，在三种平台上的结局不同：

![同一个 NVFP4 线性层，在三种平台上查候选表](/img/in-post/multi-hardware-ecosystems-and-compatibility-format-lookup.svg)

`vllm/model_executor/kernels/linear/__init__.py` 里按格式分了九张表，每张表按平台列候选：

| 表 | 格式 | CUDA | ROCm | XPU | CPU |
|---|---|---:|---:|---:|---:|
| `_POSSIBLE_KERNELS` | 低比特权重（W4A16 等） | 7 | 5 | 2 | 3 |
| `_POSSIBLE_INT8_KERNELS` | int8 权重与激活 | 3 | 2 | 1 | 2 |
| `_POSSIBLE_FP8_KERNELS` | FP8（按张量、按通道） | 7 | 8 | 4 | 5 |
| `_POSSIBLE_FP8_BLOCK_KERNELS` | FP8 分块 | 8 | 2 | 3 | 2 |
| `_POSSIBLE_WFP8A16_KERNELS` | FP8 权重、16 位激活 | 2 | 0 | 1 | 0 |
| `_POSSIBLE_MXFP8_KERNELS` | MXFP8 | 8 | 4 | 3 | — |
| `_POSSIBLE_NVFP4_KERNELS` | NVFP4 | 14 | 1 | — | — |
| `_POSSIBLE_MXFP6_KERNELS` | MXFP6 | 2 | 1 | — | — |
| `_POSSIBLE_MXFP4_KERNELS` | MXFP4 | 5 | 3 | 2 | — |

Table: 格式 × 平台：低比特线性层候选表的条目数（vLLM v0.35.0，「—」表示表里没有这个平台的键）

九张表一共 110 个条目、85 个不同的类。

**说明**：

- 每个平台在一种格式上能不能用、有几个选择，这张表就是答案；**插件平台不在任何一张表里**，要支持哪种格式，就调用 `register_linear_kernel` 往表里加；
- 这个登记函数只认 8 种格式，表却有 9 张：FP8 权重加 16 位激活那张没有对应的类型，**插件没有公开的入口支持它**；
- ROCm 的 NVFP4 与 MXFP6 只有一个候选，都是名字以 `Emulation` 开头的模拟实现：把权重还原成 BF16，再走普通的矩阵乘。**硬件上没有原生 kernel 时，放一个这样的实现垫底，保证「能跑」**；
- 表里的「0」与「—」不同：`_POSSIBLE_WFP8A16_KERNELS` 给 ROCm 和 CPU 留了空列表，注释写着「To be added」，是已知的缺口；「—」是这个平台的键根本不存在。两者在运行时的结果一样，都是报错。

### 4. 四条回退路径与代价

新卡上一个算子没有专用实现时，按层次有四条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：新卡上一个算子缺专用实现时的四条回退路径
flowchart TB
    O["<b>Llama 的一个算子</b>"]
    V{"vLLM 选择层里<br/>插件登记了实现吗"}
    X["<b>插件 kernel</b><br/>• forward_oot、attention 后端"]
    R["<b>① vLLM 的参考实现</b><br/>• CustomOp 的 forward_native"]
    Q["<b>② 格式的模拟实现</b><br/>• 反量化到 BF16 再 GEMM"]
    A{"PyTorch 里<br/>有 PrivateUse1 kernel 吗"}
    K["<b>设备上的 ATen kernel</b>"]
    C["<b>③ 组合实现</b><br/>• CompositeImplicitAutograd 拆成原语"]
    F["<b>④ cpu_fallback</b><br/>• 拷到 CPU 算完再拷回"]
    O --> V
    V -- "是" --> X
    V -- "否：普通算子" --> R
    V -- "否：低比特格式" --> Q
    R -- "每个原语" --> A
    Q -- "反量化与 GEMM" --> A
    A -- "是" --> K
    A -- "否，有组合实现" --> C
    A -- "否，没有组合实现" --> F
    C -- "拆出的原语再查" --> A
```

**说明**：

- ① ② 在 vLLM 里，③ ④ 在 PyTorch 里。前两条换的是「用哪段 Python 代码」，后两条换的是「这段代码里的每个原语在哪算」；
- attention 不在图里：它没有 ① 那样的参考实现可退，选择层落空就报错；低比特格式在插件平台上也不会自动走到 ②，要插件先把模拟实现登记进表。

四条路的代价按 Llama-3-8B（隐藏维度 4096、32 层，每步 65 次 RMSNorm）估一下，数据量按 bf16、新卡的 HBM 带宽假设与 H100 同为 3.35 TB/s，CPU 与卡之间按 PCIe 5.0 x16 单向 64 GB/s 的理论值。以下都是按字节数的估算，不是实测：

| 路径 | 例子 | 多出来的开销 | 估算 |
|---|---|---|---|
| ① 参考实现 | RMSNorm 走 `forward_native`，8 个原语逐个在卡上执行 | 中间结果写回 HBM 再读出；8 次 kernel 启动 | 8192 token 的 prefill：手写 kernel 读 64 MiB、写 64 MiB；8 个原语各读写一遍，中间结果是 fp32（128 MiB），合计约 1.1 GiB，约 9 倍 |
| ② 模拟实现 | NVFP4 的 `down_proj`（4096 × 14336） | 每次调用把整块权重反量化成 BF16 | 原生 kernel 读约 33 MB（4 bit 权重加 FP8 scale）；模拟实现读 33 MB、写 117 MB、矩阵乘再读 117 MB，合计约 268 MB，约 8 倍 |
| ③ 组合实现 | `_fused_rms_norm` 在新卡上拆成原语 | 同 ① | 同 ① |
| ④ CPU 回退 | RMSNorm 的 8 个原语都退回 CPU | 每个原语把输入拷到 CPU、输出拷回；每次都要等设备同步 | decode（batch 64，一次 512 KiB）：每次 RMSNorm 至少 16 次单向拷贝约 130 µs，每步 65 次约 8.5 ms；8192 token 的 prefill（一次 64 MiB）：每次约 17 ms，每步约 1.1 s |

Table: 四条回退路径的代价（按字节数估算）

![四条回退路径的代价画成条](/img/in-post/multi-hardware-ecosystems-and-compatibility-fallback-cost.svg)

**说明**：

1. ① ③ 的代价是**倍数级**的：结果一样、都在卡上，只是多读写几遍显存。功能先跑通、再按热点逐个补 kernel，是可以接受的节奏；
2. ② 的代价也是倍数级，但它把低比特格式最大的好处（decode 时少读权重字节）整个抵消了：用 NVFP4 的唯一理由是读得少，模拟实现读得比 BF16 还多；
3. ④ 的代价是**数量级**的，而且不只在带宽：每次回退都要把设备上的计算同步完才能拷数据，异步执行被打断，图捕获也做不了。prefill 一步慢到秒级，相当于不可用。**CPU 回退只适合「偶尔调用、数据很小」的算子**（形状计算、`.item()` 一类），不能落在每层都调用的路径上。

所以回退要不要报错，按代价分：① ② ③ 静默回退并留一条日志是合理的，vLLM 的 `CustomOp` 用 DEBUG 日志列出关着的层，`Emulation*` 排在候选表尾，都是这样；④ 落在热路径上时应该报错或至少告警，OpenReg 用黑名单让 `aten::abs` 直接报错，就是这个意思。

拿 Llama-3-8B 上两个还没有设备 kernel 的算子，各套一遍这条准则：

**例 1：`aten::silu`。**

1. 谁调用它：`SiluAndMul` 在插件平台上走 `forward_native`，每层一次，一步 32 次，热路径；
2. 退回 CPU 的代价：`SiluAndMul` 算的是 `F.silu(x[..., :d]) * x[..., d:]`，只有前一半 gate 进 `silu`。decode batch 64 时是 64 × 14336 × 2 字节 = 1.75 MiB，拷到 CPU 约 29 µs，输出一样大、拷回约 29 µs，一次约 57 µs，一步 32 次约 1.8 ms，还不算设备同步；
3. 结论：放进回退黑名单，让它报错，先把 `silu` 的设备 kernel 写出来。

**例 2：只在加载权重时调用的算子。**

1. 谁调用它：假设某个只在权重加载后处理时用到的算子没有设备 kernel。vLLM 的 Llama 每层有四个线性层（QKV、O、gate_up、down），32 层共 128 个权重，每个处理一次；
2. 退回 CPU 的代价：每个权重拷出拷回一次。一层四个权重共 4096 × (6144 + 4096 + 28672) + 14336 × 4096 ≈ 2.18 亿个参数、约 436 MB，32 层约 14 GB，按单向 64 GB/s 往返约 0.44 s，只付一次，不进每一步的时延；
3. 结论：允许静默回退，先让模型跑起来，排在热路径算子之后再补。

哪些算子算热路径，要从目标模型定：先数清一步里每个算子调用几次，再逐格记录它是原生、组合、回退还是不支持，由谁负责。做法见[《系列总结与通关自测》中的热路径覆盖与性能门禁](/operator-engineering-series-recap-and-self-test.html#rmsnorm-coverage)。CPU 上可以验回退选到了哪条路，不能代替目标卡的性能验收。

### 5. LoRA 与 MoE：默认不可用，各要补什么

前四节的例子是不带 LoRA 的稠密 Llama。插件平台什么都不覆盖时，另外两类常见的负载跑不起来：

| 负载 | 默认会怎样 | 能跑的最小做法 | 代价 |
|---|---|---|---|
| LoRA | `get_punica_wrapper` 抛 `NotImplementedError` | 返回 `"vllm.lora.punica_wrapper.punica_cpu.PunicaWrapperCPU"`，它只用 PyTorch 原语。源码注释说，能跑 PyTorch 原生实现的平台都可以继承它 | 每个请求的 A、B 用 `einsum` 等原语算，没有按 adapter 分组的 kernel；缺的原语还会退回 CPU |
| MoE，FP8 权重 | `get_moe_backends` 默认返回空字典，选不到专家 kernel | 返回「名字 → 专家类」，FP8 的 oracle 会先查它 | 只要写专家计算，路由和跨卡通信沿用 vLLM 的 |
| MoE，不量化 | 选择函数看到是插件平台，直接返回「没有 kernel」；加载不报错，第一次前向时断言失败 | 用 `register_oot` 换掉 `UnquantizedFusedMoEMethod`，或换掉整个 `RoutedExperts` | 从权重处理到前向都要自己写 |

Table: 插件平台上 LoRA 与 MoE 的默认结局与最小做法（vLLM v0.35.0）

**说明**：

- LoRA 有一份只用 PyTorch 原语的实现，所以和 RMSNorm 一样「先能跑、再变快」。这里的 `CPU` 是类名里的字，张量仍在 mycard 上；
- MoE 的不量化专家没有这样的参考实现，和 attention 一样，插件不写就不能跑。不同的是 attention 在构造时就报错，它要等到第一次前向；
- 同样是 MoE，FP8 有专门的入口，不量化的没有：各个 oracle 是逐个接上插件入口的，v0.35.0 只接了 FP8 一个。

专家类怎样写，见[《MoE 层算子（下）》的三个插件入口](/moe-layer-operators-selection-and-integration.html#5-不改-vllm-仓库三个插件入口)；LoRA 的按组 kernel 见[《LoRA 算子》](/lora-operators.html#7-用-triton-写-gpu-版按组取行的-shrink-与-expand)。

## 七、兼容的成本

> **同一个算子在 N 个平台、M 种格式上，要维护多少实现、跑多少测试？[^q7]**

### 1. N 个平台 × M 种格式

第六章的几张表都可以按格子数算账：

- RMSNorm：参考实现 1 份、手写 kernel 4 种来源：vLLM 自己的 C++ kernel、AITER、oink（由外部插件注册的 kernel）和 mycard 这样的插件；vLLM 自己这一种又是三个平台各自的同名 C++ 算子（CUDA 与 ROCm 在 vLLM 的 `csrc/` 里、XPU 在 `vllm_xpu_kernels` 里）。每一种都要和参考实现比一遍；
- attention：枚举 `AttentionBackendEnum` 里登记了五十多个名字。同一个 `FLASH_ATTN` 后端，在 CUDA、XPU、ROCm 上还是从三个不同的地方导入同名函数；
- 低比特线性层：9 种格式 × 4 个平台，110 个条目。每个条目要在它声明支持的平台上、它声明支持的每种配置下测正确性，再测性能。

**成本是乘出来的**：加一个平台，要为已有的每种格式决定「写原生 kernel、放模拟实现、还是留空报错」；加一种格式，要为已有的每个平台做同样的决定。没有决定的格子，就是用户第一次遇到时才发现的报错。

### 2. 硬件差异漏进框架核心的地方

理想情况下，平台差异只出现在平台对象的方法里。实际上，`vllm/` 目录下这些调用出现的行数：

| 判断 | 行数 |
|---|---:|
| `current_platform.is_rocm()` | 345 |
| `current_platform.is_cuda()` | 324 |
| `current_platform.is_xpu()` | 172 |
| `current_platform.is_cuda_alike()` | 106 |
| `current_platform.is_cpu()` | 92 |
| `current_platform.is_tpu()` | 13 |
| `current_platform.is_out_of_tree()` | 6 |

Table: vLLM v0.35.0 的 vllm/ 下各平台判断出现的行数

**说明**：

- 前几行是硬件差异漏出平台对象的地方，而且还在涨：三个半月前的 v0.28.0 里，`is_rocm()` 是 168 行、`is_cuda()` 是 147 行，到 v0.35.0 都翻了一倍多。`dispatch_unquantized_gemm` 就是一例，里面是 `if is_rocm() ... elif is_cpu() ...`；
- `is_out_of_tree()` 只有 6 行：框架不知道插件是哪块卡，**没法按名字给它写特判**。代价是所有插件共用同一个分支，具体怎么做全交给插件。

### 3. 每个平台一套 CI

实现之外，测试也按平台乘。vLLM v0.35.0 的 `.buildkite/` 下：

| 流水线 | 文件 | 步骤数 | 其中 `soft_fail: true` |
|---|---|---:|---:|
| 主流水线（NVIDIA GPU） | `test_areas/*.yaml` | 308 | 3 |
| AMD 镜像步骤 | 同上，步骤里带 `mirror: amd` | 236 | 0 |
| AMD 单独的流水线 | `test-amd.yaml` | 251 | 0 |
| Intel GPU | `intel_jobs/` 下 19 个文件 | 82 | 1 |
| CPU | `hardware_tests/cpu.yaml` | 10 | 2 |
| out-of-tree 插件（Intel Gaudi） | `hardware_tests/intel.yaml` | 1 | 1 |
| out-of-tree 插件（昇腾 NPU） | `hardware_tests/ascend_npu.yaml` | 0（整步注释掉） | — |

Table: vLLM v0.35.0 按硬件划分的 CI 流水线

**说明**：

- 主流水线 308 个步骤里，236 个在 AMD GPU 上再跑一遍，另外还有一份 251 步的 AMD 流水线。每加一个平台，CI 机器、维护这套 YAML 的人、排查只在这个平台上失败的用例，都要多一份；
- 插件平台的真机测试只剩 Gaudi 一个步骤，而且 `soft_fail: true`：失败不阻塞合入。昇腾那一步在 [PR #63609](https://github.com/vllm-project/vllm/pull/63609) 里和其他「运行时现装依赖、版本没钉住」的任务一起停掉了，等安装包锁定版本后再开；
- 主流水线里有一步「Platform and Stat Logger Plugins」，装上假平台 `vllm_add_dummy_platform` 测 entry point 发现和 `register_oot`，不需要真的硬件。**主仓库对插件的承诺只到接口这一层**，插件文档的「Compatibility Guarantee」一节也这样写：接口会保持可用，但插件要自己保证与目标 vLLM 版本兼容，接口变化时以弃用日志通知。

### 4. 让硬件差异留在插件里的设计

把前几章的机制归纳起来，一个框架要同时对接几种形态的生态、又不让硬件差异进入核心，需要五条：

1. **契约与参考实现硬件无关，且只有一份**：`CustomOp.forward_native`、PyTorch 的 `CompositeImplicitAutograd`。它们既是正确性的基准，也是任何平台的保底实现；
2. **实现的登记簿对任何来源开放**：`register_oot`、`register_backend`、`register_linear_kernel`、PyTorch 的 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, ...)`。实现可以来自主仓库、厂商库、外部 kernel 包或插件，登记的方式相同；
3. **默认选择由平台对象给出，部署者可以覆盖**：`apply_config_platform_defaults`、`get_attn_backend_cls`、按平台分键的候选表。同一个算子在不同平台上的默认顺序可以相反（第五章第 3 节）；
4. **框架按能力查询，不按名字判断**：`supports_fp8()`、`support_static_graph_mode()`、`fp8_dtype()`，而不是 `is_rocm()`。插件平台只有 `is_out_of_tree()` 一个名字，按名字判断对它天然无效；
5. **每个缺口都有明确的结局**：要么有一个不挑硬件的兜底（`forward_native`、大多数 `Emulation*`），要么尽早报错（attention 后端为空、低比特格式无候选），不让一个算子悄悄退到 CPU 上的热路径里。

把这五条放到 `mycard` 上同一次 `self.input_layernorm(x)` 调用里，它们依次起作用：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：mycard 上一次 RMSNorm 调用经过的五条设计原则
flowchart TB
    A["<b>① 契约与参考实现只有一份</b><br/>• layernorm.py 的 RMSNorm 和 forward_native<br/>• llama.py 不知道有 mycard"]
    B["<b>② 登记簿对任何来源开放</b><br/>• 插件用 @RMSNorm.register_oot 登记子类<br/>• 和其他插件是同一种登记方式"]
    C["<b>③ 默认选择由平台对象给出</b><br/>• custom_ops 按有没有 Inductor 填默认值<br/>• 平台类可以改，部署者还能再改"]
    D["<b>④ 按能力查询</b><br/>• forward_oot 开头检查 dtype 与参数<br/>• 带 var_hidden_size 时不支持"]
    E["<b>⑤ 缺口有明确的结局</b><br/>• 不支持就落到 forward_native，必定能算<br/>• 原语退 CPU 时，黑名单让热路径报错"]
    A --> B --> C --> D --> E
```

**说明**：

- 五个框里写的都是第五章插件里的真实代码，**框架核心一行没改**：模型文件、`RMSNorm` 层都不知道 `mycard` 的存在；
- ④ 在这里体现为 `forward_oot` 开头的检查，在平台层是 `supports_fp8()` 一类方法。两者都是「问能不能」，而不是「问是谁」；
- 五条说的是选择层要具备的性质，由哪一套机制承担可以换。v0.35.0 里 CUDA、ROCm、XPU 的 RMSNorm 还由另一套机制 vLLM IR 挑选实现，上游已决定去掉这一层，迁回 `CustomOp`（见[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)），五条性质没有变。

每条原则被违反时，都能在钉住的版本里找到实例或算出代价：

| 违反的原则 | 例子 | 代价 |
|---|---|---|
| ① 参考实现跟着硬件走 | attention 没有硬件无关的参考实现 | 插件不返回后端，启动即报 `Invalid attention backend for mycard`，一步都跑不了 |
| ② 登记簿只对主仓库开放 | `register_linear_kernel` 只认 8 种类型，候选表有 9 张 | FP8 权重加 16 位激活这张表插件进不去，只能改 vLLM 源码或放弃这种格式 |
| ③ 默认选择写进模型文件或环境变量 | ROCm 上 MoE 共享专家融合 | 开关判断散在十二个模型文件里；新平台想要同样的优化，还得再改一遍 |
| ④ 按名字判断 | `vllm/` 下 `is_rocm()` 345 行、`is_cuda()` 324 行 | 这些判断在插件平台上全为假；ROCm 上为某个问题写的特判，新卡遇到同样的问题也用不上，只能走通用默认 |
| ⑤ 缺口悄悄退到 CPU | `aten::silu` 没有设备 kernel 时退回 CPU | decode batch 64 每步多约 1.8 ms；RMSNorm 的原语全退回 CPU 时，8192 token 的 prefill 每步约 1.1 s |

Table: 违反五条原则的例子与代价

这五条对应四种生态形态时的分工：

| 生态形态 | 例子 | 落在登记簿里的实现来自 | 平台对象做什么 |
|---|---|---|---|
| 厂商基础库加第三方领域库 | CUDA | vLLM 的 `csrc/`、FlashAttention 分支、FlashInfer、DeepGEMM、cuBLAS | 按 compute capability 排序 |
| 厂商提供到领域库层 | ROCm | vLLM 的 `csrc/rocm/`、AITER、hipBLASLt | 按 AITER 开关与架构排序 |
| 引擎专属 kernel 在外部包 | XPU | `vllm_xpu_kernels` 注册的同名算子 | 导入外部包，复用同一个 Python 函数 |
| 平台整体在外部 | TPU、out-of-tree 插件 | 外部包或插件 | 插件自己的平台类 |

Table: 四种生态形态与框架的对接方式

## 八、本文小结

1. **一块卡的软件栈分七层**：运行时与驱动、编译器、厂商基础库、PyTorch 设备层、领域库与模板、引擎专属 kernel、vLLM 平台类。新卡除了 PyTorch 预留的 `PrivateUse1` 分发键，每一层都要设备方自己带来。
2. **ROCm 靠改名与冒充复用 CUDA**：hipify 按 3404 条映射把 CUDA 源码改成 HIP，ROCm 版 PyTorch 让 HIP 设备冒充 `cuda` 设备、注册在 `CUDA` 分发键上；对不上的是语义，GFX9 的 wavefront 是 64 线程，写死 32 的 warp 规约会让 RMSNorm 输出偏大 41%。
3. **生态形态差在厂商覆盖到哪一层、代码放在哪**：CUDA 的领域库由第三方填满，ROCm 的由 AMD 自己的 AITER 提供，XPU 的 kernel 在外部包，TPU 连平台类都在外部包。新卡只能是「全部在外部包」。
4. **PyTorch 侧用 `PrivateUse1` 接入**：设备扩展注册运行时（guard、分配器、钩子）、12 个管内存的最小算子和一个全局 fallback，经 entry point 组 `torch.backends` 在 `import torch` 时自动加载；没实现的算子先拆组合实现，再退回 CPU。
5. **vLLM 侧用 `vllm.platform_plugins` 接入**：插件的探测函数返回平台类名，插件优先于内置平台，同时只能激活一个插件；插件平台的 `_enum` 是 `PlatformEnum.OOT`，框架只能判断「是不是插件」，判断不出是哪块卡。
6. **Llama 用到的算子选择扩展点有四个**：`CustomOp` 写子类、覆盖 `forward_oot`、用 `register_oot` 登记；`PluggableLayer` 用 `register_oot` 整层替换；attention 用 `get_attn_backend_cls`；低比特线性层用 `register_linear_kernel`。前两个不覆盖时走参考实现或树内的层，后两个不覆盖时报错。LoRA 和 MoE 另有入口，不覆盖时也不能用。
7. **登记了不等于会走到**：`custom_ops` 是总开关，用 Inductor 编译时默认 `none`，其他情况默认 `all`。没有 Inductor 后端的新卡，手写 kernel 默认就生效；有的话默认让 Inductor 去融合。单独打开要写类名 `+RMSNorm`，不是 `+rms_norm`。
8. **回退分四层，代价差别很大**：参考实现、组合实现与格式模拟是倍数级的代价，可以静默回退；CPU 回退是数量级的代价，还会打断异步执行，不能落在热路径上。
9. **兼容的成本是乘出来的**：9 种格式 × 4 个平台的低比特线性层有 110 个候选条目，主流水线 308 个步骤里 236 个要在 AMD 上再跑一遍；插件平台的真机测试只有一个 soft fail 的步骤，主仓库对插件的承诺只到接口。
10. **不让硬件差异进入核心**：契约与参考实现只有一份，登记簿对任何来源开放，默认选择由平台对象给出，框架按能力查询而不按名字判断，每个缺口要么有必定成功的兜底、要么尽早报错。
11. **接入要验收三件事**：登记对了（构造出来的是插件的子类）、真被选中（`_forward_method` 是 `forward_oot`，profiler 里是 `_mycard::rms_norm` 而不是原语或 `aten::_to_cpu`）、算得对（与 `forward_native` 比，hidden 测到 4096 以上）。vLLM 树内的 RMSNorm 测试在插件平台上跳过，插件要自己写。

**落地顺序**：

1. 写 PyTorch 设备扩展：运行时、12 个最小算子、全局 fallback 加热路径算子的黑名单，`import torch` 后能 `torch.empty(4, device="mycard")`；
2. 补 Llama 每步都调的 ATen 算子：`addmm`、`mm`、`silu`、`mul` 等，用 `_dispatch_has_kernel_for_dispatch_key` 逐个确认；
3. 写 vLLM 平台类：`_enum`、`device_type`、`dispatch_key = "PrivateUse1"`、worker、通信类，确认日志里有 `Platform plugin mycard is activated`；
4. 写 attention 后端，让模型能构造、能前向；
5. 让 RMSNorm 用上新卡的 kernel：写子类、覆盖 `forward_oot`、用 `register_oot` 登记，确认 `custom_ops` 开着，按第五章第 7 节验收；
6. 抓 profiler，按 `aten::_to_cpu` 和原语的次数排热点，逐个补 kernel；需要量化格式时再 `register_linear_kernel`。

## 九、自测

1. 一台机器上同时装了 `mycard` 插件包，而且有一块 NVIDIA GPU，两个探测函数都返回了类名。vLLM 会用哪个平台？如果再装一个也能探测到的插件呢？

   <details markdown="1"><summary>答案</summary>
   只有一个插件激活时用插件平台 `MyCardPlatform`：`resolve_current_platform_cls_qualname` 先看 out-of-tree 插件，正好一个就选它，不管内置平台激活了几个。两个插件同时激活时抛 `RuntimeError("Only one platform plugin can be activated ...")`。
   </details>

2. 插件用 `@RMSNorm.register_oot` 登记了 `MyCardRMSNorm`，新卡有 Inductor 后端，部署者什么都没配。Llama 第一层的 RMSNorm 走哪个实现？部署者加上 `custom_ops=["+rms_norm"]` 会怎样？

   <details markdown="1"><summary>答案</summary>
   走参考实现。用 Inductor 编译时 `custom_ops` 自动填 `"none"`，构造出来的虽然是 `MyCardRMSNorm`，`dispatch_forward` 看到它关着，就选了 `forward_native`。加 `"+rms_norm"` 没有用：`register_oot` 把子类的 `name` 改成了类名 `RMSNorm`，日志里只有一条「has no effect」的警告。要写 `"+RMSNorm"`。
   </details>

3. 同一个插件，改用 `--enforce-eager` 启动，其余不变。RMSNorm 走哪个实现？这时每个元素的显存读写量和参考实现差多少？

   <details markdown="1"><summary>答案</summary>
   走 `forward_oot`，也就是 `torch.ops._mycard.rms_norm`。`--enforce-eager` 把编译模式设成 `NONE`，`custom_ops` 自动填 `"all"`。手写 kernel 每元素读写 4 字节；参考实现不编译时是 8 个原语逐个执行，每元素 36 字节，差 9 倍。
   </details>

4. 一个 `PrivateUse1` 设备扩展只实现了文档里的 12 个最小算子并注册了全局 `cpu_fallback`。在这块卡上调用 `torch.ops.aten._fused_rms_norm` 时会发生什么？调用 `x.view(-1)` 时呢？

   <details markdown="1"><summary>答案</summary>
   `_fused_rms_norm` 没有 `PrivateUse1` 实现，但有 `CompositeImplicitAutograd: rms_norm_composite`，于是拆成 `pow`、`mean`、`rsqrt`、`mul` 等原语逐个分发；这些原语也没有设备实现，又没有组合实现，各自走 `cpu_fallback`：拷到 CPU 算完再拷回。`view` 在最小集合里，由设备扩展自己实现，不分配内存；它要是没实现，`cpu_fallback` 对视图算子只能告警或报错，因为 CPU 上的视图和设备存储不是同一块内存。
   </details>

5. 一个 NVFP4 量化的 Llama 在 ROCm 上加载时会选到哪个线性层 kernel？在插件平台上呢？

   <details markdown="1"><summary>答案</summary>
   ROCm 的 `_POSSIBLE_NVFP4_KERNELS` 只有 `EmulationNvFp4LinearKernel`，选中它：每次调用把权重反量化成 BF16 再矩阵乘，`down_proj` 一次读写的字节数约为原生 kernel 的 8 倍。插件平台不在表里，候选为空，抛 `ValueError("Failed to find a kernel that can implement the NVFP4 linear layer ...")`；插件要用 `register_linear_kernel(..., PlatformEnum.OOT, "nvfp4")` 登记实现。
   </details>

6. 插件平台什么都不覆盖时，attention 和 RMSNorm 一个报错、一个能跑。为什么两者的结局不同？

   <details markdown="1"><summary>答案</summary>
   RMSNorm 是 `CustomOp`，有一份用 PyTorch 原语写成的参考实现，`forward_oot` 默认就调用 `forward_native`，任何平台都能退到它。attention 没有参考实现：`Platform.get_attn_backend_cls` 默认返回空字符串，选择器拿到空字符串就抛 `ValueError`。attention 的实现依赖 KV cache 布局和每步的元数据，这两样都由后端定义，框架给不出一个通用的兜底。
   </details>

7. 在 8192 token 的 prefill 里，新卡的 RMSNorm 如果 8 个原语全部退回 CPU，按 PCIe 5.0 x16 单向 64 GB/s 估算，一步的 65 次 RMSNorm 光拷贝要多久？这说明什么？

   <details markdown="1"><summary>答案</summary>
   一次输入 8192 × 4096 × 2 字节 = 64 MiB，单向拷贝约 1.05 ms；8 个原语各拷进拷出一次，一次 RMSNorm 约 16.8 ms，65 次约 1.1 s。这还不算 CPU 计算和每次回退前的设备同步。CPU 回退的代价是数量级的，不能落在每层都调用的算子上，这类算子要么写设备 kernel，要么在回退黑名单里直接报错。
   </details>

8. 一个手写的 CUDA kernel 用 `__shfl_xor_sync` 做 warp 内求和，交换距离依次是 16、8、4、2、1。hipify 之后在 MI300（GFX9）上跑，64 个线程各持一个 1，线程 0 拿到多少？放进 RMSNorm 的平方和规约，输出会偏多少？

   <details markdown="1"><summary>答案</summary>
   先说 hipify：`__shfl_xor_sync` 不在 v2.14.0 的映射表里，要像 vLLM 的 `csrc/core/cuda_compat.h` 那样手写宏换成 `__shfl_xor`。换过之后，GFX9 一个 wavefront 64 个线程，距离 16 到 1 的五轮交换只在前 32、后 32 个线程内部各自求和，线程 0 拿到 32 而不是 64。平方和少一半，均值小一半，缩放系数 $$1/\sqrt{\text{均值}}$$ 大 $$\sqrt{2}$$ 倍，输出整体偏大约 41%。修法是从 `WARP_SIZE / 2` 开始折半，64 宽时多一轮距离 32 的交换。
   </details>

9. mycard 的 RMSNorm kernel 在 bf16 里累加平方和。验收测试只用 `hidden_size=8` 时能发现这个问题吗？换成 4096、输入全是 1 呢？

   <details markdown="1"><summary>答案</summary>
   `hidden_size=8` 时发现不了：8 个平方的和远小于 256，bf16 的 8 位有效位还能精确表示，结果与参考实现一致。hidden 4096、全是 1 时，bf16 累加到 256 后再加 1 会舍入回 256，均值算成 256 / 4096 = 0.0625，系数是 4，输出 4 而不是 1；差 3.0，bf16 允许的约 0.017（atol 1e-3 加 rtol 1.6e-2 × 1），`assert_close` 失败。所以验收要照 vLLM 测试的 `COMMON_HIDDEN_SIZES` 测到 2048 以上的真实隐藏维度。
   </details>

## 十、附录：mycard 接入的症状、定位与修法

下表是接入时最常遇到的情况，每一条的报错文字、日志与开关都出自 PyTorch v2.14.0 与 vLLM v0.35.0 的源码：

| 症状 | 怎么定位 | 原因与修法 |
|---|---|---|
| `import torch` 就失败：`Failed to load the backend extension: torch_mycard. You can disable extension auto-loading with TORCH_DEVICE_BACKEND_AUTOLOAD=0.` | 设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 后 `import torch` 成功，再手动 `import torch_mycard` 看真正的异常 | 设备扩展导入时出错（缺动态库、注册冲突），`torch/__init__.py` 把它包成 `RuntimeError`；修设备扩展本身 |
| 日志里没有 `Platform plugin mycard is activated`，vLLM 用了内置平台或 `UnspecifiedPlatform` | 日志开头 `Available plugins for group vllm.platform_plugins:` 下没有 `mycard`：entry point 没装上；有 `Failed to load plugin mycard`：入口模块导入失败；有 `Platform plugin mycard failed during detection.`：探测函数抛了异常，堆栈在日志里；都没有：探测函数返回了 `None` | 按日志修对应的那一步；设了 `VLLM_PLUGINS` 时，先看名单里有没有 `mycard` |
| `RuntimeError: Only one platform plugin can be activated, but got: [...]` | 列表里是同时激活的插件名 | 环境里装了两个都能探测到硬件的插件；用 `VLLM_PLUGINS=mycard,mycard_ops` 只加载一个 |
| RMSNorm 一直走参考实现，DEBUG 日志里没有 `Instantiating custom op: RMSNorm using` | 查 `VLLM_PLUGINS`；查 entry point 组 `vllm.general_plugins` | 子类没登记上。`VLLM_PLUGINS` 对两个组都生效，只写 `mycard` 会把 `mycard_ops` 过滤掉 |
| 同上，但有那条日志，且 `disabled custom ops` 里有 `RMSNorm` | 看 `custom_ops` 的值；有没有 `Op 'rms_norm' not present in model` 的警告 | 开关没开：用了 Inductor 编译，默认是 `none`；或者写成了 `+rms_norm`。要开就写 `+RMSNorm` |
| 加载插件时 `AssertionError: Duplicate op name: RMSNorm` | 看堆栈里第二次登记是谁 | 登记写在了会重复执行的函数里，或两个插件都登记了 `RMSNorm`；把登记移到模块顶层 |
| 构造模型时 `ValueError: Invalid attention backend for mycard` | — | `get_attn_backend_cls` 没覆盖，默认返回空字符串；返回插件的后端类名 |
| 加载量化模型时 `ValueError: Failed to find a kernel that can implement the ... linear layer` | 看报错里的格式名 | 这种格式的候选表里没有 `OOT` 键；用 `register_linear_kernel(..., PlatformEnum.OOT, kernel_type)` 登记。FP8 权重 + 16 位激活那张表没有登记入口 |
| 能跑但很慢，越大的 batch 越慢 | profiler 里有和层数成比例的 `aten::_to_cpu`；`torch._C._dispatch_has_kernel_for_dispatch_key("aten::addmm", "PrivateUse1")` 一类检查对热点算子返回 `False` | 热路径上的算子走了 `cpu_fallback`；补设备 kernel，或者先把它放进回退黑名单让它报错，逼自己补 |
| 告警 `The operator aten::... appears to be a view operator, but it has no implementation for the backend "..."` | 告警里的算子名 | 视图算子不能回退 CPU：`cpu_fallback` 默认只告警（`error_on_views=false`）、结果不可靠；补这个视图算子的设备实现 |
| vLLM 的自定义算子在 mycard 张量上走了 CPU，或报 `Could not run 'vllm::...' with arguments from the 'mycard' backend` | 查平台类的 `dispatch_key` | `dispatch_key` 留着默认的 `"CPU"`，`direct_register_custom_op` 把 vLLM 的自定义算子挂在 `CPU` 键上；mycard 张量的 `PrivateUse1` 格是空的，有全局 fallback 时被拷到 CPU 上跑，没有时报错。设成 `"PrivateUse1"` |
| ROCm 上手写的 warp 规约结果只在 MI300 一类卡上不对 | `grep` 写死的 32、`__shfl_xor_sync` | GFX9 的 wavefront 是 64 线程（第二章第 3 节）；改用 `WARP_SIZE` 和 `VLLM_SHFL_XOR_SYNC` |
| 插件的 CI 全绿，但自己的 kernel 从没被测过 | `pytest -rs` 的跳过原因 | vLLM 树内的 RMSNorm 测试在插件平台上 `skip`；按第 7 节写插件自己的测试 |

Table: mycard 接入时常见的症状、定位与修法（PyTorch v2.14.0、vLLM v0.35.0）

前三行发生在「找到平台」之前，后面的发生在「找到平台」之后。

[^q0]: 插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退及其黑名单、`torch.distributed` 进程组后端，经 `torch.backends` 组自动加载）；vLLM 的平台类（`PlatformEnum.OOT`、`device_type`、`dispatch_key`、worker、通信类，经 `vllm.platform_plugins` 组发现）；算子实现与默认选择（`register_oot` 登记的 `CustomOp` 与 `PluggableLayer` 子类、`apply_config_platform_defaults` 里定的默认开关、`get_attn_backend_cls` 返回的 attention 后端、`register_linear_kernel` 登记的低比特 kernel，经 `vllm.general_plugins` 组登记）；覆盖矩阵里的缺口与回退定义（哪些格子走参考实现、哪些报错）。不该碰的：层的参考实现、模型代码、调度器与 KV cache 管理、其他平台的平台类。需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。详见[第五章](#五贯穿例子让-llama-的-rmsnorm-与-attention-在新卡上跑起来)。
[^q1]: 用一份硬件无关的契约加开放的登记簿加平台给的默认选择。契约与参考实现（`CustomOp.forward_native`、PyTorch 的组合实现）只有一份，同时是正确性基准和任何平台的保底；实现的登记簿（`register_oot`、attention 的 `register_backend`、`register_linear_kernel`、`TORCH_LIBRARY_IMPL`）不关心实现来自主仓库、厂商库、外部 kernel 包还是插件；默认顺序由平台对象给出，部署者可以覆盖。四种形态由此对接：CUDA 的实现来自 vLLM `csrc/` 与第三方领域库，ROCm 的来自 `csrc/rocm/` 与厂商的 AITER，XPU 的来自外部包 `vllm_xpu_kernels` 注册的同名算子，TPU 和插件连平台类都在外部。框架按能力查询（`supports_fp8()` 等）而不按名字判断，每个缺口要么有必定成功的兜底，要么尽早报错。详见[第七章第 4 节](#4-让硬件差异留在插件里的设计)。
[^q2]: CUDA：GEMM 少数形状走 vLLM 的 skinny GEMM，其余走 `F.linear` 到 cuBLAS / cuBLASLt，attention 是 vLLM 维护的 FlashAttention 分支与 FlashInfer，小算子在 `vllm._C_stable_libtorch`，通信是 NCCL 加 custom all-reduce，领域库与模板有 CUTLASS v4.7.1、FlashInfer 0.7.6.post1 等。ROCm：设备名与分发键都借用 `cuda` / `CUDA`，GEMM 是 vLLM 的 skinny GEMM、少数形状的 AITER GEMM，其余 hipBLASLt；attention 是 vLLM 的 `ROCM_ATTN`、AITER 与 Triton；通信是 RCCL；领域库层由厂商的 AITER v0.1.30.post2 提供。XPU：分发键 `XPU`，vLLM 层的 kernel 全部来自外部包 `vllm_xpu_kernels` 0.1.18，通信 xccl。TPU：平台类与 kernel 都在外部包 `tpu-inference` 0.32.0。CPU：vLLM 自己的 `csrc/cpu`、oneDNN、可选的 zentorch，通信 gloo。详见[第二章](#二生态形态各层算子由谁提供)。
[^q3]: 先实现 PyTorch v2.14.0 接入文档列出的 12 个最小算子：`empty.memory_format`、`empty_strided`、`as_strided`、`view`、`_reshape_alias`、`resize_`、`_copy_from`、`_copy_from_and_resize`、`_local_scalar_dense` 和三个 `set_` 重载，都是分配、视图与拷贝，再注册一个全局 fallback（通常是 `at::native::cpu_fallback`）。其余算子在新卡上的去向：有 `PrivateUse1` 实现就用；没有但有 `CompositeImplicitAutograd` 组合实现，就拆成原语再分发；都没有就走 fallback，把参数拷到 CPU、跑 CPU kernel、把结果拷回。视图算子不能回退。之后按热点补 `addmm`、`mm`、`silu`、`mul` 这类每步都调用的算子。详见[第三章第 3 节](#3-最小算子集合与-cpu-回退)。
[^q4]: 靠 Python 的 entry point。插件包在元数据里声明属于 `vllm.platform_plugins` 组，值是一个探测函数；第一次访问 `current_platform` 时，`resolve_current_platform_cls_qualname` 调用五个内置探测函数和所有插件的探测函数，返回类名的算激活。正好一个插件激活就用它（优先于内置平台），两个以上报错；没有插件时用唯一激活的内置平台，都没有时用 `UnspecifiedPlatform`。类名经 `resolve_obj_by_qualname` 实例化后缓存在模块变量里。`current_platform` 惰性解析，是为了让插件能先 `from vllm.platforms import Platform` 继承它。详见[第四章第 1 节](#1-entry-point-与-current_platform-的解析)。
[^q5]: 默认走参考实现：`RMSNorm` 是 `CustomOp`，插件平台上 `forward_oot` 默认就是 `forward_native`。换成新卡的 kernel 要做两件事。一、登记：写 `RMSNorm` 的子类、覆盖 `forward_oot`，用 `@RMSNorm.register_oot` 登记，经 `vllm.general_plugins` 组在 worker 启动时加载。二、确认开关：`custom_ops` 用 Inductor 编译时默认 `none`，会走 `forward_native`；不编译或用自己的编译器时默认 `all`，走 `forward_oot`。单独打开要写 `+RMSNorm`，因为 `register_oot` 把子类的 `name` 改成了类名。新卡没有 Inductor 后端时手写 kernel 默认就生效；有的话默认让 Inductor 融合，实测手写 kernel 更快时再在平台类里打开。详见[第五章第 3 节](#3-rmsnorm登记插件的子类确认开关打开)。
[^q6]: 四条：① vLLM 的参考实现（`CustomOp.forward_native`），② 低比特格式的模拟实现（`Emulation*`，反量化到 BF16 再 GEMM），③ PyTorch 的 `CompositeImplicitAutograd` 组合实现，④ PyTorch 的 `cpu_fallback`。按 Llama-3-8B 估算：①③ 多读写几遍显存，约为手写 kernel 的数倍；② NVFP4 的 `down_proj` 读写约 268 MB 对 33 MB，约 8 倍，抵消了低比特格式少读字节的意义；④ 每次把张量拷到 CPU 再拷回，8192 token 的 prefill 里一次 RMSNorm 光拷贝约 17 ms，每步约 1.1 s，还会打断异步执行与图捕获，是数量级的代价。①②③ 可以静默回退留日志，④ 落在热路径上应报错。attention 没有可退的参考实现，选择落空直接报错。详见[第六章第 4 节](#4-四条回退路径与代价)。
[^q7]: 按格子数乘。RMSNorm 是 1 份参考实现、4 种来源的手写 kernel，vLLM 自己那一种背后又是 CUDA、ROCm、XPU 三份同名 C++ 算子；同一个 `FLASH_ATTN` 后端在三个平台上从三个地方导入 kernel；低比特线性层 9 种格式 × 4 个平台，九张表共 110 个条目、85 个类，其中有空列表（「To be added」）和只有模拟实现的格子。测试同样按平台乘：主流水线 308 个步骤，其中 236 个在 AMD 上再跑一遍，AMD 另有 251 步的流水线，插件平台的真机测试只有一个 soft fail 的步骤。加一个平台要为每种格式做一次「原生、模拟还是报错」的决定，加一种格式要为每个平台做一次。详见[第七章](#七兼容的成本)。
