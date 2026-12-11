---
layout: post
series: operator-engineering
title: "算子工程（14）：多硬件生态的形态与兼容"
subtitle: "Multi-Hardware Ecosystems: How Operators Are Supplied, Plugged In and Kept Compatible"
tags: [Operator, Kernel, PyTorch, vLLM, Hardware, Architecture, AI-Infra]
catalog: true
---

前面十三篇的例子几乎都跑在一块 H100 上。[《一个算子的构成》](/anatomy-of-an-operator.html)拆开的那行 RMSNorm，在 CUDA 上有 `native` 和 `vllm_c` 两个可用的实现；[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)比较的几套选择机制，候选表也都是按 CUDA 排的。这一篇换一个问题：同一份 vLLM 代码要在 CUDA、[ROCm](# "tip: AMD 的 GPU 软件栈，相当于 CUDA 在 AMD GPU 上的对应物；HIP 是它的 C++ 编程接口。")、[XPU](# "tip: PyTorch 和 vLLM 对 Intel GPU 的设备名。")、[TPU](# "tip: Tensor Processing Unit，Google 的张量加速器。") 和 CPU 上都跑，再加上一块框架还不认识的新卡，算子从哪里来，选择层要怎样搭，才不至于每加一种硬件就改一遍框架。

贯穿全篇的例子还是 Llama 解码层，但换一块卡。假设有一块新加速卡，下文叫它 `mycard`，要以 out-of-tree（树外，即代码不进 vLLM 主仓库）插件的方式接进 vLLM v0.28.0。什么都不做的时候，Llama 第一层的这两行会这样：

```python title="vllm/model_executor/models/llama.py：LlamaDecoderLayer 里的两处调用（v0.28.0，节选）"
hidden_states = self.input_layernorm(hidden_states)
...
attn_output = self.attn(q, k, v)
```

第一行能跑，但跑的是什么要看新卡在 PyTorch 里实现了多少算子：`vllm_c` 只对 CUDA、ROCm、XPU 声明了可用，新卡上只剩参考实现 `native`，它是一串 PyTorch 原语，新卡缺哪个原语，那个原语就退回 CPU 算。第二行直接失败：`Platform.get_attn_backend_cls` 的默认实现返回空字符串，选择器抛出 `ValueError("Invalid attention backend for mycard")`。本文的核心问题是：

> **接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？[^q0] 面对算子分布形态不同的几种硬件生态，框架怎样同时兼容？[^q1]**

> **框架兼容多种硬件，靠的不是在核心代码里为每种硬件写分支，而是三样东西：硬件无关的算子契约与参考实现，向任何来源开放的实现登记簿，以及由平台对象给出的默认选择。新卡的全部工作都落在这三样东西留出的扩展点上。**

## 一、总览

本文按**一块新卡接进来要经过的路径**来组织：先看现有几种硬件生态各层的算子由谁提供（第二章），再看新卡怎样先接进 PyTorch（第三章）、再接进 vLLM（第四章），用 Llama 的 RMSNorm 与 attention 把两层接入走一遍（第五章），然后清点接进来之后哪些算子有、哪些缺、缺了怎么回退（第六章），最后算一笔兼容多种硬件的总账（第七章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一块新卡从生态形态到兼容成本
flowchart TB
    C2["<b>生态形态（第二章）</b><br/>• CUDA、ROCm、XPU、TPU、CPU 各层算子由谁提供<br/>• 厂商库覆盖到哪一层、代码放在哪"]
    subgraph GP["接入（第三到五章）"]
        direction TB
        C3["<b>PyTorch 侧接入（第三章）</b><br/>• PrivateUse1 分发键与设备运行时<br/>• 最小算子集合与 CPU 回退"]
        C4["<b>vLLM 侧接入（第四章）</b><br/>• vllm.platform_plugins 与 Platform 接口<br/>• 模型层的四个扩展点"]
        C5["<b>贯穿例子（第五章）</b><br/>• RMSNorm：import_ir_kernels 与默认优先级<br/>• attention：自己的 AttentionBackend"]
        C3 -- "再接推理引擎" --> C4
        C4 -- "扩展点落到一个模型上" --> C5
    end
    subgraph GC["覆盖与代价（第六、七章）"]
        direction TB
        C6["<b>覆盖矩阵与回退（第六章）</b><br/>• 平台 × 能力、平台 × 实现、格式 × 平台<br/>• 四条回退路径的代价"]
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

- **现状：生态形态**：以 vLLM `vllm/platforms/` 下的平台类和各平台的依赖为证据，比较几种生态在各层的覆盖程度（[第二章](#二生态形态各层算子由谁提供)）。
- **接入 ① PyTorch 侧**：PyTorch v2.14.0 给 out-of-tree 设备留的 `PrivateUse1` 分发键与自动加载机制，最小算子集合与 CPU 回退（[第三章](#三pytorch-侧的接入privateuse1)）。
- **接入 ② vLLM 侧**：`vllm.platform_plugins` 平台插件、`Platform` 接口与模型层的四个扩展点（[第四章](#四vllm-侧的接入out-of-tree-平台插件)）。
- **接入 ③ 贯穿例子**：把两层接入落到 `mycard` 上，让 Llama 的 RMSNorm 与 attention 跑起来（[第五章](#五贯穿例子让-llama-的-rmsnorm-与-attention-在新卡上跑起来)）。
- **覆盖 ① 覆盖矩阵与回退**：三张矩阵列出哪些算子有、哪些缺，四条回退路径各付什么代价（[第六章](#六覆盖矩阵与回退)）。
- **覆盖 ② 兼容的成本**：同一个算子在多平台、多格式下的实现与测试数量，以及不让硬件差异进入框架核心的设计（[第七章](#七兼容的成本)）。

本文用到的两个接入层，以及每一层留给硬件的扩展点：

| 层 | 新卡在这一层是什么 | 扩展点（源码原名） | 发现方式 |
|---|---|---|---|
| PyTorch v2.14.0 | 一个 `PrivateUse1` 设备，改名为 `mycard` | `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`<br/>`C10_REGISTER_GUARD_IMPL`、`REGISTER_ALLOCATOR`<br/>`torch.utils.rename_privateuse1_backend` | entry point 组 `torch.backends` |
| vLLM v0.28.0 | 一个 `PlatformEnum.OOT` 平台 | `Platform` 子类<br/>`import_ir_kernels`、`get_default_ir_op_priority`<br/>`CustomOp.forward_oot`、`register_oot`<br/>`register_backend`、`register_linear_kernel` | entry point 组 `vllm.platform_plugins` |

Table: 新卡在 PyTorch 与 vLLM 两层的扩展点

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 生态形态 | Llama 一层在五个平台上的算子来源<br/>厂商库覆盖到哪一层<br/>kernel 代码放在主仓库里还是外面 |
| 三 | PyTorch 侧的接入 | 分发键<br/>out-of-tree 设备扩展要注册的东西<br/>最小算子集合与 CPU 回退<br/>编译器的设备接口 |
| 四 | vLLM 侧的接入 | entry point 与 `current_platform` 的解析<br/>`Platform` 接口<br/>模型层的四个扩展点 |
| 五 | 贯穿例子 | 插件包的骨架<br/>启动时的调用顺序<br/>RMSNorm、attention、其余算子<br/>插件里写了什么、没碰什么 |
| 六 | 覆盖矩阵与回退 | 平台 × 能力<br/>平台 × 实现<br/>格式 × 平台<br/>四条回退路径与代价 |
| 七 | 兼容的成本 | N × M 的实现与测试<br/>漏进核心的硬件差异<br/>每个平台一套 CI<br/>让差异留在插件里的设计 |
| 八 | 本文小结 |  |
| 九 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、生态形态：各层算子由谁提供

> **同样跑一层 Llama，CUDA、ROCm、XPU、TPU、CPU 上的算子各由谁提供？[^q2]**

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)把算子库分成四层：硬件厂商库、独立领域库、框架与编译器、引擎专属。那篇的例子只有 CUDA。换到别的硬件，同样四层还在，但每层由谁来填、填得有多满，各不相同。

### 1. Llama 一层在五个平台上的算子来源

vLLM v0.28.0 的 `vllm/platforms/` 下有五个内置平台的探测函数（`builtin_platform_plugins` 里的 `tpu`、`cuda`、`rocm`、`xpu`、`cpu`），每个平台一个类。把 Llama 一层用到的算子按平台列出来，来源如下：

| 层 | CUDA | ROCm | XPU | TPU | CPU |
|---|---|---|---|---|---|
| 平台类 | `cuda.py` 的 `CudaPlatformBase` | `rocm.py` 的 `RocmPlatform` | `xpu.py` 的 `XPUPlatform` | `tpu.py` 只有 20 行，把 `TpuPlatform` 指向外部包 `tpu_inference` | `cpu.py` 的 `CpuPlatform`（AMD Zen 上另有 `ZenCpuPlatform`） |
| PyTorch 设备名 / 分发键 | `cuda` / `CUDA` | `cuda` / `CUDA` | `xpu` / `XPU` | 由外部包决定 | `cpu` / `CPU` |
| 稠密 GEMM | `F.linear` → cuBLAS、cuBLASLt | vLLM 的 skinny GEMM（`wvSplitK` 等）<br/>少数形状走 AITER 的 Triton GEMM<br/>其余 `F.linear` → hipBLASLt | `F.linear`（PyTorch 的 XPU 实现） | 由外部包决定 | zentorch（Zen）<br/>`weight_packed_linear`<br/>oneDNN<br/>最后 `F.linear` |
| attention | vLLM 维护的 FlashAttention 分支<br/>FlashInfer<br/>Triton | vLLM 的 `ROCM_ATTN`<br/>AITER<br/>Triton | `vllm_xpu_kernels` 的 FlashAttention<br/>Triton | 由外部包决定 | vLLM 的 `CPU_ATTN` |
| 归一化、激活等小算子 | `vllm._C_stable_libtorch` | `vllm._C`、`vllm._rocm_C`<br/>AITER | `vllm_xpu_kernels._C` | 由外部包决定 | `vllm._C` / `_C_AVX512` / `_C_AVX2` |
| 集合通信 | NCCL（`libnccl.so.2`）<br/>custom all-reduce | RCCL（`librccl.so.1`）<br/>custom all-reduce（gfx94、gfx95） | xccl（`XpuCommunicator`） | 由外部包决定 | gloo（`CpuCommunicator`） |
| 领域库与模板 | CUTLASS v4.4.2<br/>CuTe DSL 4.6.2<br/>FlashInfer 0.6.16.post3<br/>cuDNN frontend | AITER v0.1.19 | `vllm_xpu_kernels` 0.1.13.2 | `tpu-inference` 0.26.0 | zentorch（可选） |

Table: Llama 一层的算子在五个平台上的来源（vLLM v0.28.0）

表里的每一格都有源码出处：设备名与分发键是各平台类的 `device_type`、`dispatch_key`；GEMM 来自 `vllm/model_executor/layers/utils.py` 的 `dispatch_unquantized_gemm`，它对 ROCm 返回 `rocm_unquantized_gemm`、对 CPU 返回 `cpu_unquantized_gemm`、其余返回 `F.linear`；通信库的文件名来自 `vllm/utils/nccl.py`，`torch.version.cuda` 不为空时加载 `libnccl.so.2`，`torch.version.hip` 不为空时加载 `librccl.so.1`；版本号来自 `requirements/cuda.txt`、`requirements/xpu.txt`、`requirements/tpu.txt`、`CMakeLists.txt` 里的 `CUTLASS_REVISION` 和 `docker/Dockerfile.rocm_base` 里的 `AITER_BRANCH`。

[cuBLAS](# "tip: NVIDIA 的稠密线性代数库；cuBLASLt 是它的轻量版接口，可以选算法、融合 epilogue。")、[cuDNN](# "tip: NVIDIA 的深度神经网络原语库：卷积、归一化、attention 等。")、[CUTLASS](# "tip: CUDA Templates for Linear Algebra Subroutines，NVIDIA 开源的 GEMM 与卷积 C++ 模板库；CuTe DSL 是它的 Python 前端。")、[RCCL](# "tip: ROCm Communication Collectives Library，AMD 对应 NCCL 的集合通信库，接口与 NCCL 相同。")、[hipBLASLt](# "tip: AMD 对应 cuBLASLt 的 GEMM 库；rocBLAS 对应 cuBLAS。")、[AITER](# "tip: AI Tensor Engine for ROCm，AMD 为 ROCm 提供的高性能算子库，覆盖 attention、MoE、归一化、GEMM 等。") 这几个名字下文直接使用。

### 2. 厂商库覆盖到哪一层

同样四层，三种生态填法不同：

**1、CUDA：厂商库覆盖底下两层，领域库由第三方填满。**

NVIDIA 提供厂商基础库（cuBLAS、cuDNN、NCCL）和 kernel 模板（CUTLASS、CuTe DSL），再往上的领域库层是 FlashAttention、FlashInfer、DeepGEMM 这类由领域团队或社区维护的项目。vLLM 的 CUDA 依赖里这一层最厚：`requirements/cuda.txt` 除 PyTorch 外还钉了 FlashInfer、CuTe DSL、cuDNN frontend、TileLang 等十几个包，`CMakeLists.txt` 按 tag 拉进 CUTLASS，`cmake/external_projects/vllm_flash_attn.cmake` 按 commit 拉进 vLLM 自己维护的 FlashAttention 分支。`Platform.support_deep_gemm` 也只在 CUDA 平台上（Hopper、Blackwell）返回真。

**2、ROCm：接口与 CUDA 一一对应，领域库由厂商自己提供。**

ROCm 的每个基础库都对着 CUDA 的一个：rocBLAS / hipBLASLt 对 cuBLAS / cuBLASLt，[MIOpen](# "tip: AMD 对应 cuDNN 的深度学习原语库。") 对 cuDNN，RCCL 对 NCCL，[CK](# "tip: Composable Kernel，AMD 的 kernel 模板库，地位相当于 CUTLASS。") 对 CUTLASS。对应到连 PyTorch 都不区分：PyTorch v2.14.0 的 `docs/source/notes/hip.rst` 写明 ROCm 构建「有意复用 `torch.cuda` 接口」，设备名就是 `cuda`，所以 vLLM 的 `RocmPlatform` 把 `device_type` 设成 `"cuda"`、`dispatch_key` 设成 `"CUDA"`。`torch.backends.cuda.preferred_blas_library` 在 ROCm 上可以在 hipBLAS、hipBLASLt、CK 之间选，`aten/src/ATen/native/miopen/` 下是 MIOpen 的卷积、归一化与 RNN 实现。

差别在领域库层：这一层在 ROCm 上主要由厂商自己的 AITER 提供，它同时提供 attention、MoE、归一化、GEMM。vLLM 里 AITER 一边是 IR 算子的 `aiter` provider（`vllm/kernels/aiter_ops.py`），一边是 attention 后端 `ROCM_AITER_FA`、`ROCM_AITER_UNIFIED_ATTN` 和低比特线性层的多个候选。PyTorch 自己的 ROCm 构建也用到它：`aten/src/ATen/CMakeLists.txt` 为 gfx942、gfx950 构建基于 CK 的 SDPA 时，把 `third_party/aiter` 的头文件加进了包含路径。

**3、XPU、TPU：引擎这一层的 kernel 由主仓库之外的包提供。**

XPU 在 PyTorch 里有自己的分发键 `XPU`，ATen 算子来自 `third_party/xpu.txt` 钉住 commit 的 torch-xpu-ops。到了 vLLM 这一层，XPU 的 kernel 不在 vLLM 的 `csrc/` 里：`vllm/platforms/xpu.py` 开头导入 `vllm_xpu_kernels._C`、`_moe_C`、`_xpu_C` 三个扩展，`XPUPlatform.import_kernels` 不导入 vLLM 自己的 `_C`。TPU 走得更远：连平台类都在外部包 `tpu_inference` 里，vLLM 仓库里只剩一个 20 行的转发文件和 `requirements/tpu.txt` 里的 `tpu-inference==0.26.0`。

### 3. kernel 代码放在主仓库里还是外面

把同一张表换一个角度，按「代码放在哪」排：

| 形态 | 平台类 | 引擎专属 kernel | 例子 |
|---|---|---|---|
| 全部在主仓库 | `vllm/platforms/` | `csrc/` | CUDA、ROCm（`csrc/rocm/`）、CPU（`csrc/cpu/`） |
| 平台类在主仓库，kernel 在外部包 | `vllm/platforms/` | 外部包 | XPU（`vllm_xpu_kernels`） |
| 全部在外部包 | 外部包 | 外部包 | TPU（`tpu-inference`）；所有 out-of-tree 插件 |

Table: 三种代码放置形态

**说明**：

1. 往下一行，主仓库为这块硬件要维护的代码越少，硬件方的发版节奏越独立；代价是接口变了时，外部包要跟着改。XPU 的 `vllm_c` provider 就是一例：`vllm/kernels/vllm_c.py` 把它声明为在 XPU 上可用（`GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()`），调用的仍是 `torch.ops._C.rms_norm`；XPU 平台不导入 vLLM 自己的 `_C`，这个名字只能来自它导入的外部扩展 `vllm_xpu_kernels._C`（按导入关系推断，未在 XPU 上核实）。**provider 的代码共用，同名算子的实现由各平台的扩展各自注册**，PyTorch 的分发键负责把调用送到对的那一份；
2. 同一形态内部的版本也不一致：`requirements/cuda.txt` 钉 PyPI 上的 `torch==2.13.0`，`docker/Dockerfile.rocm_base` 却从 ROCm 的 PyTorch 分支源码构建（注释写着 release/2.12），Triton、FlashAttention、AITER 也都在镜像里按分支或 commit 编出来。这类差别属于[《依赖、构建与交付》](/dependencies-build-and-delivery.html)的内容，这里只记住一点：**每多一种硬件，就多一套钉版本的清单**。

一块新卡接进来时，只能落在最后一行：平台类、kernel、通信、worker 都在插件包里。第三到第五章讲这一行怎样落地。

## 三、PyTorch 侧的接入：PrivateUse1

> **一块新卡要在 PyTorch 里先实现哪些算子，其余几千个算子怎么办？[^q3]**

vLLM 的模型代码最终调用的是 PyTorch 算子：`F.linear`、`F.silu`、`torch.empty`。新卡先要让 PyTorch 认识它，张量才能放上去。

### 1. 分发键：ROCm 借用 CUDA，XPU 在树内，新卡用 PrivateUse1

[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)讲过，PyTorch 按张量带的分发键（DispatchKey）查表找实现。三种已有硬件拿到分发键的方式不同：

- ROCm 不要新键：ROCm 构建复用 `torch.cuda` 接口和 `cuda` 设备名，HIP kernel 注册在 `CUDA` 键上；
- XPU 有树内的专用键 `XPU`，`native_functions.yaml` 里有 `XPU:` 一类的分发条目，比如 `_fused_rms_norm` 的 `XPU: _fused_rms_norm_xpu`；
- 不在树内的设备共用预留的 `PrivateUse1`（`torchgen/model.py` 预留了 `PrivateUse1`、`PrivateUse2`、`PrivateUse3` 三个）。PyTorch v2.14.0 的加速器接入文档写的是：「理论上，之后所有新加速器都共用 `PrivateUse1`」。

`PrivateUse1` 是一个空位：树内没有任何 ATen 算子为它注册实现，全部由设备扩展在运行时填进去。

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

12 个算子管的都是「内存在哪、怎么搬」，没有一个做计算。计算交给最后一行的 fallback。OpenReg 注册的全局回退是 PyTorch 提供的 `at::native::cpu_fallback`，它做三步：把所有设备上的张量参数用 `at::_to_cpu` 拷到 CPU，调用这个算子的 CPU 实现，再把结果拷回设备。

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
- 视图算子不能回退：`cpu_fallback` 遇到视图算子时告警（或按参数报错），因为 CPU 上建出来的视图和设备上的存储不是同一块内存。这正是最小集合里要有 `view`、`as_strided` 的原因；
- OpenReg 还演示了一种选择性回退：全局 fallback 里放一张黑名单，`aten::abs` 在名单里就直接报错，而不是悄悄退回 CPU。**回退要不要报错，PyTorch 把决定权交给了设备扩展**。

### 4. 编译器的设备接口

vLLM 默认用 `torch.compile` 加 Inductor 编译模型，新卡要被编译器看见，还要两处注册：

- Dynamo 的设备接口：OpenReg 的 `torch_openreg/compiler.py` 里定义 `OpenRegInterface(DeviceInterface)`，调用 `register_interface_for_device`，Dynamo 追踪时靠它查询当前设备、切换设备；
- Inductor 的代码生成后端：`torch/_inductor/codegen/common.py` 的 `register_backend_for_device(device, device_scheduling, device_wrapper_codegen, ...)`。对 `PrivateUse1` 设备，Inductor 还会尝试从 `torch.<设备名>` 模块里取 `Scheduling`、`PythonWrapperCodegen`、`CppWrapperCodegen` 自动注册。

没有 Inductor 后端时，编译路径走不通，模型只能以 eager 方式跑，或者由设备方提供自己的 `torch.compile` 后端（OpenReg 用 `register_backend` 注册了一个名为 `openreg` 的 Dynamo 后端作演示）。这一点直接影响第五章 RMSNorm 的默认实现怎么选。

## 四、vLLM 侧的接入：out-of-tree 平台插件

> **vLLM 怎样在不改自己代码的情况下发现并加载一个新平台？[^q4]**

[《大模型推理系统揭秘（12）：硬件解耦：如何不让芯片差异污染 Serving 核心？》](/hardware-abstraction-and-portability.html)讲过 `Platform` 抽象和 out-of-tree 插件的分工。这一章只看与算子有关的部分：插件怎样被找到、平台对象里哪些方法决定算子的选择、模型层留了哪些口子。

### 1. entry point 与 `current_platform` 的解析

vLLM 里到处在用的 `current_platform` 是一个惰性求值的模块属性，第一次被访问时才解析：

```python title="vllm/platforms/__init__.py：resolve_current_platform_cls_qualname（v0.28.0，节选）"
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
            pass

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

节选省略了开头对 `VLLM_TARGET_DEVICE=cpu` 的特判、日志和异常信息的文字。

**说明**：

- [第一步](#load-group)读 entry point 组 `vllm.platform_plugins`（`PLATFORM_PLUGINS_GROUP`），得到「插件名 → 探测函数」的字典；环境变量 `VLLM_PLUGINS` 可以限定只加载其中几个；
- [第二步](#probe)把五个内置探测函数和插件的探测函数**全部调用一遍**。探测函数在当前机器上找到了自己的硬件，就返回平台类的全限定名，否则返回 `None`；抛异常也当作没找到。内置的 `cuda_platform_plugin` 用 NVML 数卡，`rocm_platform_plugin` 用 amdsmi，`tpu_platform_plugin` 看能不能导入 `libtpu`；
- [第三步](#rules)按规则裁决：**out-of-tree 插件优先于内置平台**，同时激活两个插件或两个内置平台都报错；一个都没有时落到 `UnspecifiedPlatform`。插件优先这一条让一块「既像 CUDA 又不是 CUDA」的卡可以用插件覆盖内置判断。

解析用到的数据结构与平台类层次：

![vLLM v0.28.0 解析 current_platform 的数据结构与 Platform 类层次](/img/in-post/multi-hardware-ecosystems-and-compatibility-platform-resolution.svg)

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

`vllm/platforms/interface.py` 的 `Platform` 类有 83 个方法（含属性），绝大多数有默认实现。vLLM 的插件文档 `docs/design/plugin_system.md` 列出了插件至少要实现的几项，按与算子的关系分组：

| 分组 | 方法或属性 | 默认值 | 插件要做什么 |
|---|---|---|---|
| 身份 | `_enum` | 无 | 设为 `PlatformEnum.OOT` |
| ^^ | `device_type`、`device_name` | 无 | PyTorch 里的设备名（`rename_privateuse1_backend` 之后的名字）；`device_name` 一般与它相同 |
| ^^ | `dispatch_key` | `"CPU"` | 设为 `"PrivateUse1"`，vLLM 用 `direct_register_custom_op` 注册自己的算子时挂在这个键上 |
| 运行时 | `check_and_update_config` | 什么都不做 | 至少要把 `parallel_config.worker_cls` 设成插件的 worker 类 |
| ^^ | `get_device_communicator_cls` | `DeviceCommunicatorBase` | 返回插件的通信类；默认类直接调用 `torch.distributed` |
| 算子选择 | `get_attn_backend_cls` | 返回 `""` | 返回插件的 attention 后端类名，**没有默认可用的实现** |
| ^^ | `import_kernels` | 尝试导入 `vllm._C` | 导入插件自己的 C++ 扩展 |
| ^^ | `import_ir_kernels` | 导入 `vllm.kernels` | 再导入插件注册 provider 的模块 |
| ^^ | `get_default_ir_op_priority` | 所有 IR 算子 `["native"]` | 把插件的 provider 排到 `native` 前面 |

Table: 插件平台类要覆盖的 Platform 方法（vLLM v0.28.0）

表的后三行就是总纲说的「平台对象通过 `import_ir_kernels` 注册自己的 provider、通过 `get_default_ir_op_priority` 给出默认优先级」。IR 算子的 provider、优先级表和装表规则，[《一个算子的构成》](/anatomy-of-an-operator.html#五选择两次分发)已经讲过，这里只看平台对象在其中的位置：

```python title="vllm/platforms/interface.py：Platform 的两个 IR 方法（v0.28.0，节选）"
@classmethod
def import_ir_kernels(cls) -> None:
    """
    The default implementation imports ``vllm.kernels``, which registers
    the built-in IR op implementations. Out-of-tree (OOT) platforms should
    override this method to import their own kernel modules.
    """
    import vllm.kernels  # noqa: F401

@classmethod
def get_default_ir_op_priority(
    cls, vllm_config: "VllmConfig"
) -> "IrOpPriorityConfig":
    """Get the default IR op priority for the current platform."""
    from vllm.config.kernel import IrOpPriorityConfig

    # Native always used by default. Platforms can override this behavior.
    return IrOpPriorityConfig.with_default(["native"])
```

**说明**：

- `import_ir_kernels` 由 `IrOpPriorityConfig._iter_op_priorities` 调用，也就是 worker 启动、装优先级表之前。**provider 是在装表前一刻按平台导入的**：插件的 provider 模块只在插件平台上被导入，不会出现在 CUDA 进程里；
- `get_default_ir_op_priority` 由 `KernelConfig.set_platform_defaults` 调用，结果追加在部署者配置的表后面。默认值只有 `native`，所以一个什么都不覆盖的插件平台，RMSNorm 永远走参考实现。

### 3. 模型层的四个扩展点

IR 算子目前只有 `rms_norm` 和 `fused_add_rms_norm` 两个（`vllm/ir/ops/__init__.py`）。其余算子各有各的选择机制，每一种都给插件留了一个口子：

| 选择机制 | 管哪些算子 | 插件的口子 | 不覆盖时插件平台上走哪 |
|---|---|---|---|
| IR 算子 | `rms_norm`、`fused_add_rms_norm` | `import_ir_kernels` 里注册 provider，`get_default_ir_op_priority` 排序 | `native` |
| `CustomOp` | RoPE、`SiluAndMul`、量化等四十多个层 | 子类覆盖 `forward_oot`；或用 `@RMSNorm.register_oot` 这类写法整类替换 | `forward_native` |
| attention 后端 | 所有 attention 层 | `get_attn_backend_cls` 返回类名；`register_backend(AttentionBackendEnum.CUSTOM)` 登记 | 报错 |
| 低比特线性层 | 九种量化格式的 GEMM | `register_linear_kernel(cls, PlatformEnum.OOT, kernel_type)` | 报错（第六章第 3 节） |

Table: 模型层的四种选择机制与插件的口子

`CustomOp` 那一行的两种写法在源码里是这样实现的：

```python title="vllm/model_executor/custom_op.py：CustomOp 的 OOT 分支（v0.28.0，节选）"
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
        if current_platform.is_rocm():
            return self.forward_hip
        ...
        # !ref oot-dispatch +1
        elif current_platform.is_out_of_tree():
            return self.forward_oot
        else:
            return self.forward_cuda
```

节选省略了 `__new__` 里的异常处理与日志、`dispatch_forward` 里 CPU、TPU、XPU 的分支和 `CustomOp` 被关闭时的处理。

**说明**：

- [整类替换](#oot-new)：插件用 `@RotaryEmbedding.register_oot` 装饰一个子类，它就按父类的类名登记进 `op_registry_oot`；模型代码以后 `RotaryEmbedding(...)` 构造出来的其实是插件的子类。vLLM 自带的测试插件 `tests/plugins/vllm_add_dummy_platform` 就这样替换了 `RotaryEmbedding`，测试断言构造出来的类名是 `DummyRotaryEmbedding`。**模型代码一行不改**，换掉的是构造时查的那张表；
- [默认等于参考实现](#oot-default)：v0.28.0 里没有一个树内的 `CustomOp` 子类覆盖 `forward_oot`，插件平台上所有 `CustomOp` 默认都走 `forward_native`；
- [插件平台只有一个分支](#oot-dispatch)：所有插件共用 `forward_oot`。两块不同的新卡想在同一个 `CustomOp` 上走不同实现，只能各自用 `register_oot` 换类，不能指望框架为它们各开一个 `forward_xxx`。

## 五、贯穿例子：让 Llama 的 RMSNorm 与 attention 在新卡上跑起来

> **新卡上的 RMSNorm 默认走哪个实现，换成自己的 kernel 要改哪两个方法？[^q5]**

现在把前两章落到 `mycard` 上。目标很小：一个不量化、单卡（不开张量并行）的 Llama，让 RMSNorm 用新卡的 kernel、attention 用新卡的后端，其余算子先能跑。下面的代码都是示意，包名、类名是虚构的，用到的 vLLM 与 PyTorch 接口都是 v0.28.0 / v2.14.0 源码里的真名。

### 1. 插件包的骨架

一个插件分发包里放两个 entry point，分别给 PyTorch 和 vLLM：

```toml title="pyproject.toml：新卡插件包的两个 entry point（示意）"
[project.entry-points."torch.backends"]
torch_mycard = "torch_mycard:_autoload"

[project.entry-points."vllm.platform_plugins"]
mycard = "mycard_vllm:register"
```

`torch_mycard` 是第三章的设备扩展：导入时完成 `PrivateUse1` 的各项注册，把设备改名为 `mycard`。`mycard_vllm.register` 是 vLLM 的探测函数，在机器上找到卡时返回平台类名 `"mycard_vllm.platform.MyCardPlatform"`，否则返回 `None`。平台类覆盖第四章表里的那几项：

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
    # !ref ir-import +2
    def import_ir_kernels(cls) -> None:
        super().import_ir_kernels()
        import mycard_vllm.ir_kernels  # noqa: F401

    @classmethod
    # !ref ir-priority +5
    def get_default_ir_op_priority(cls, vllm_config):
        from vllm.config.kernel import IrOpPriorityConfig

        return IrOpPriorityConfig.with_default(
            ["native"], rms_norm=["mycard", "native"]
        )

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
- [`import_ir_kernels`](#ir-import) 先调父类导入内置的 `vllm.kernels`，再导入插件注册 provider 的模块，第 3 节给出这个模块；
- [`get_default_ir_op_priority`](#ir-priority) 只给 `rms_norm` 换了顺序，其余 IR 算子仍是 `native`。Llama 每层第二次及以后的归一化带残差，调用的是 `fused_add_rms_norm`，要同样注册一个 provider 并在这里排序（ROCm 平台就把两者设成同一张表），示意从略；
- [`get_attn_backend_cls`](#attn) 不看参数，直接返回插件的后端类名，第 4 节讲这个类要实现什么。

### 2. 启动时插件的方法依次被调用

这些方法不是同时生效的。按 vLLM v0.28.0 的启动顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：启动 vLLM 时 mycard 插件的方法依次被调用
flowchart TB
    T["<b>import torch</b><br/>• torch.backends 组：导入 torch_mycard<br/>• PrivateUse1 改名为 mycard"]
    P["<b>第一次访问 current_platform</b><br/>• 探测：只有 mycard 返回类名<br/>• 实例化 MyCardPlatform"]
    V["<b>VllmConfig.__post_init__</b><br/>• apply_config_platform_defaults<br/>• set_platform_defaults → get_default_ir_op_priority<br/>• check_and_update_config：设 worker_cls"]
    W["<b>worker 进程：WorkerBase.__init__</b><br/>• ir_op_priority.set_default()<br/>• 其中先调 import_ir_kernels，再装表"]
    M["<b>构造模型</b><br/>• CustomOp.dispatch_forward → forward_oot<br/>• Attention 层 → get_attn_backend_cls"]
    R["<b>每一步前向</b><br/>• rms_norm：dispatch 选中 mycard<br/>• attention：MyCardAttentionBackend 的 impl"]
    T -- "vllm 导入时访问平台" --> P
    P -- "解析配置" --> V
    V -- "按 worker_cls 起进程" --> W
    W -- "加载权重前" --> M
    M -- "开始服务" --> R
```

**说明**：

- `get_default_ir_op_priority` 在 `check_and_update_config` **之前**被调用：`VllmConfig.__post_init__` 先调 `apply_config_platform_defaults`，再定编译模式、调 `kernel_config.set_platform_defaults`，很靠后才调 `check_and_update_config`。插件如果要关编译、改 `custom_ops`，应该放在 `apply_config_platform_defaults` 里，否则优先级表是按改之前的编译设置算的；
- provider 模块是在 worker 进程里导入的（`import_ir_kernels`），优先级表是在主进程里算的。两边都要装插件包，vLLM 的插件文档也要求入口函数可以在多个进程里重复执行。

### 3. RMSNorm：注册 provider、给出默认优先级

`import_ir_kernels` 导入的模块里，用 [`register_impl`](/anatomy-of-an-operator.html#四实现同一契约下的四个-provider) 把新卡的 kernel 注册成 `rms_norm` 的 provider：

```python title="mycard_vllm/ir_kernels.py：把新卡的 RMSNorm 注册成 provider（示意）"
import torch
from torch import Tensor

from vllm import ir

# !ref mc-sa +4
rms_on_mycard = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None
    and x.dtype in (torch.float16, torch.bfloat16)
    and (weight is None or weight.dtype == x.dtype)
)


@ir.ops.rms_norm.register_impl("mycard", supports_args=rms_on_mycard)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    # !ref mc-call +2
    output = torch.empty_like(x)
    torch.ops._mycard.rms_norm(output, x, weight, epsilon)
    return output
```

**说明**：

- 签名逐字照抄参考实现，连新卡不支持的 `variance_size` 也照抄，否则注册时 schema 比对失败；[`supports_args`](#mc-sa) 声明不支持的参数组合，这些调用会静默回退到 `native`；
- `supported` 用默认值 `True`：这个模块只在 `MyCardPlatform.import_ir_kernels` 里被导入，平台判断已经由「谁导入它」完成了；
- [函数体](#mc-call)和 `vllm_c` 是同一个形状：按函数式契约分配输出，再调用设备扩展注册的 `torch.ops._mycard.rms_norm`。契约文件 `vllm/ir/ops/layernorm.py`、模型文件 `llama.py`、`RMSNorm` 层一个字都没动。

再由平台类的 [`get_default_ir_op_priority`](#ir-priority) 把 `mycard` 排到 `native` 前面。ROCm 平台给 AITER 排序用的是同一个方法，只是多了几个条件：

```python title="vllm/platforms/rocm.py：RocmPlatform.get_default_ir_op_priority（v0.28.0，节选）"
cc = vllm_config.compilation_config
using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
default = ["native"] if using_inductor else ["vllm_c", "native"]

#  Aiter rms norm perform best when CUDA Graph capture is enabled.
# TODO(luka/TJ) remove env vars completely
    # !ref aiter-cond +5
if (
    cc.cudagraph_mode != CUDAGraphMode.NONE
    and envs.VLLM_ROCM_USE_AITER
    and envs.VLLM_ROCM_USE_AITER_RMSNORM
    and not on_rdna4()
):
    rms_norm = ["aiter"] + default
else:
    rms_norm = default

return IrOpPriorityConfig.with_default(
    default, rms_norm=rms_norm, fused_add_rms_norm=rms_norm
)
```

节选省略了方法签名、两处 `import` 和一条 TODO 注释。

**说明**：

- [四个条件同时成立](#aiter-cond)才把 `aiter` 排在最前：`cudagraph_mode` 不是 `NONE`；`VLLM_ROCM_USE_AITER` 为真（默认 `False`，是 AITER 的总开关）；`VLLM_ROCM_USE_AITER_RMSNORM` 为真（默认 `True`）；不是 RDNA4 架构；
- 第一个条件的求值时机有一处边界（按源码推断，未在 ROCm 上实测）：`set_platform_defaults` 调用时优化级别的默认值还没填进去，没显式设置时 `cudagraph_mode` 是 `None`，条件为真。只有 `--enforce-eager` 或显式 `cudagraph_mode=none` 已经把它设成 `NONE`，条件才为假；
- 注意排序的方向：开编译时 CUDA 的默认表是 `["native"]`，让 Inductor 去融合；ROCm 开 CUDA Graph 时却把手写的 `aiter` 排在 `native` 前面，注释给的理由是 AITER 的 RMSNorm 在捕获 CUDA Graph 时最快。**同一个算子在不同平台上的默认选择可以相反，这个决定属于平台对象，不属于算子契约**。用环境变量控制排序的问题在[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#七越层写法)里讲过。

新卡该怎样排，取决于第三章第 4 节：新卡如果没有 Inductor 后端，编译路径走不通，部署时要关掉编译，`native` 就是一串在卡上逐个执行的原语（缺的退回 CPU），手写 kernel 应该排第一；如果有 Inductor 后端，就要像 CUDA 和 ROCm 一样比较「Inductor 融合后的 `native`」和「手写 kernel」哪个快，再决定开编译时的默认表。

| 新卡的情况 | 装表前 | 装好的表 | 一次 bf16 的 RMSNorm 调用 |
|---|---|---|---|
| 插件不覆盖 `get_default_ir_op_priority` | `native` | `native` | 参考实现的 8 个原语，逐个在卡上执行或退回 CPU |
| 覆盖成 `mycard, native` | `mycard, native` | `mycard, native` | `supports_args` 通过，走 `torch.ops._mycard.rms_norm` |
| 同上，模型传了 `variance_size` | `mycard, native` | `mycard, native` | `supports_args` 不通过，静默回退到 `native` |
| 部署者在 `ir_op_priority` 里写了 `vllm_c` | `vllm_c, mycard, native` | `mycard, native` | `vllm_c` 在插件平台上 `supported` 为假，装表时被去掉 |

Table: mycard 平台上 rms_norm 的优先级表

### 4. attention：返回自己的 AttentionBackend

attention 没有参考实现可退。选择器 `_cached_get_attn_backend` 拿到平台返回的类名，空字符串就抛 `ValueError`。插件要提供一个 `AttentionBackend` 子类（`vllm/v1/attention/backend.py`），四个抽象方法必须实现：

| 方法 | 返回什么 | 为什么需要 |
|---|---|---|
| `get_name` | 后端名 | 日志与配置 |
| `get_impl_cls` | `AttentionImpl` 子类，`forward` 里调用设备的 attention kernel | 真正的计算 |
| `get_builder_cls` | `AttentionMetadataBuilder` 子类，每一步把调度结果翻译成 kernel 要的元数据 | 每个 kernel 要的元数据不同（块表、序列长度、分段信息） |
| `get_kv_cache_shape` | 给定块数、块大小、KV 头数、头维度时的 KV cache 张量形状 | KV cache 的内存布局由 kernel 决定 |

Table: AttentionBackend 必须实现的四个方法

还有一组带默认值的能力声明（`supports_head_size`、`supports_dtype`、`supports_kv_cache_dtype`、`supports_block_size` 等），内置平台的选择器靠它们过滤候选；插件平台的 `get_attn_backend_cls` 直接返回类名，不经过这一步，所以**插件要自己在 `check_and_update_config` 里拒绝后端不支持的配置**，否则错误会推迟到第一次前向时才出现。

attention 层怎样调用后端，还受 `Platform.opaque_attention_op` 控制。CUDA、ROCm、XPU、CPU 都返回 `True`：attention 层经过一个不透明的自定义算子 `torch.ops.vllm.unified_attention_with_output`，编译器只看见一个节点。插件平台默认 `False`：attention 层直接调用同名的 Python 函数，由 `torch.compile` 追踪进去。插件要是把它改成 `True`，调用就经过那个自定义算子；它用 `direct_register_custom_op` 注册，挂在 `current_platform.dispatch_key` 上，这是第四章表里 `dispatch_key` 要设成 `"PrivateUse1"` 的原因之一。

### 5. 线性层、RoPE、激活与 all-reduce

RMSNorm 和 attention 之外，Llama 一层还有六个算子。插件什么都不写时，它们在新卡上这样执行：

| 算子 | vLLM 里的选择 | 新卡上默认走哪 | 落到 PyTorch 的哪一层 |
|---|---|---|---|
| QKV、O、gate_up、down 四个投影 | `dispatch_unquantized_gemm` 对非 ROCm、非 CPU 平台返回 `F.linear` | `F.linear` | `aten::addmm` / `aten::mm` 的 `PrivateUse1` 实现，没有就退回 CPU |
| RoPE | `CustomOp`：`forward_oot` → `forward_native` | PyTorch 原语组合 | 切片、乘、加、拼接，逐个分发 |
| `SiluAndMul` | `CustomOp`：`forward_oot` → `forward_native` | `F.silu(x[..., :d]) * x[..., d:]` | `aten::silu`、`aten::mul` |
| KV cache 写入 | attention 后端的 impl | 插件的后端 | 插件自己的 kernel |
| all-reduce（张量并行时） | `get_device_communicator_cls` | 默认 `DeviceCommunicatorBase` | `torch.distributed.all_reduce`，用设备扩展注册的进程组后端 |
| 采样 | `TopKTopPSampler` 按平台选 `forward_*` | 非 CUDA、ROCm、XPU、CPU 时走 `forward_native` | `aten::topk`、`softmax` 等 |

Table: 插件不写时 Llama 其余算子在新卡上的去向

**这六个算子都能跑，前提是第三章的设备扩展实现了足够多的 ATen 算子**；缺的那些不会报错，只会悄悄退回 CPU。所以新卡接入时，PyTorch 侧要优先补的不是那 12 个最小算子之外的随便哪个，而是 `addmm`、`mm`、`silu`、`mul` 这些 Llama 每一步都要调几十次的。

### 6. 插件里写了什么、没碰什么

把第五章写过的东西归一下类，就是本文第一个核心问题的答案：

| 落在插件里 | 位置 |
|---|---|
| 设备运行时与 ATen 算子、CPU 回退的黑名单、进程组后端 | `torch_mycard`（`torch.backends` 组） |
| 平台身份、worker、通信类 | `MyCardPlatform` |
| RMSNorm 的 provider 与默认优先级 | `import_ir_kernels`、`get_default_ir_op_priority` |
| attention 后端与 KV cache 布局 | `get_attn_backend_cls` 返回的类 |
| 想覆盖的 `CustomOp`、低比特线性层 kernel | `register_oot`、`register_linear_kernel` |

Table: mycard 接入时落在插件里的工作

没碰的：`vllm/ir/ops/layernorm.py` 里的契约与参考实现、`tolerances.py` 里的容忍度、`llama.py` 和所有模型文件、调度器与 KV cache 管理、其他平台的优先级表。**一个新平台要改模型代码才能跑起来，说明那个算子的选择层没有分出来**；这时该补的是选择层的扩展点，而不是在模型里加一个 `if`。

## 六、覆盖矩阵与回退

> **新卡缺算子时有哪几条回退路径，各付出什么代价？[^q6]**

第五章让两个算子跑通了。一个平台到底支持到什么程度，要用矩阵看：平台 × 能力、平台 × 实现、格式 × 平台。

### 1. 平台 × 能力：`Platform` 子类覆盖的方法

`CudaPlatformBase`、`RocmPlatform`、`XPUPlatform`、`CpuPlatform` 四个类体里分别定义了 37、40、31、21 个方法。与算子有关的几项：

| 方法 | CUDA | ROCm | XPU | CPU | 插件平台的默认值 |
|---|---|---|---|---|---|
| `dist_backend` | `nccl` | `nccl`（加载 RCCL） | `xccl` | `gloo` | `""` |
| `get_default_ir_op_priority` | 覆盖（`oink` 开关） | 覆盖（`aiter` 条件） | 覆盖 | 不覆盖：`native` | `native` |
| `get_attn_backend_cls` | 按 compute capability 排五个候选 | 按 AITER 开关排三到五个候选 | `FLASH_ATTN`，fp32 等退到 `TRITON_ATTN` | `CPU_ATTN` | `""`：报错 |
| `use_custom_allreduce` | `True` | gfx94、gfx95 上 `True` | `False` | `False` | `False` |
| `support_static_graph_mode`（图捕获） | `True` | `True` | `True` | `False` | `False` |
| `supports_fp8` | compute capability ≥ 8.9 | CDNA 或 RDNA4 | `True` | `False` | `False` |
| `fp8_dtype` | `float8_e4m3fn` | gfx94 上 `float8_e4m3fnuz`，其余 `float8_e4m3fn` | `float8_e4m3fn` | `float8_e4m3fn`（默认） | `float8_e4m3fn` |
| `get_device_communicator_cls` | `CudaCommunicator` | `CudaCommunicator` | `XpuCommunicator` | `CpuCommunicator` | `DeviceCommunicatorBase` |
| `get_punica_wrapper`（LoRA） | GPU 版 | GPU 版 | XPU 版或 GPU 版 | CPU 版 | 抛 `NotImplementedError` |

Table: 平台 × 能力：各 Platform 子类在算子相关方法上的取值（vLLM v0.28.0）

**说明**：

- ROCm 与 CUDA 共用 `CudaCommunicator`、`PunicaWrapperGPU`、`CUDAGraphWrapper`：接口对齐的生态，框架里能直接复用大段代码；
- 最后一列是插件平台什么都不覆盖时拿到的东西。**能力默认全关、选择默认走参考实现、没有参考实现的地方报错**：图捕获、FP8、custom all-reduce 默认不可用，LoRA 和 attention 不覆盖就不能用；
- `fp8_dtype` 一行是格式差异进入平台对象的例子：gfx94（MI300 一代）原生支持的是 [FNUZ](# "tip: Finite, No negative zero, Unsigned zero 的缩写：FP8 的另一种编码，没有负零和无穷，指数偏置也与 OCP 标准的 e4m3fn 不同。") 编码的 FP8，权重加载、量化 kernel 都要按平台给的类型走。

### 2. 平台 × 实现：同一个算子在各平台上的候选

把 Llama 一层用到的四类算子按平台列出候选，并按来源着色：

![平台 × 实现：Llama 一层的四类算子在五个平台上的候选（vLLM v0.28.0）](/img/in-post/multi-hardware-ecosystems-and-compatibility-provider-matrix.svg)

**说明**：

- 每格从上到下是选择顺序，最后一项是兜底。rms_norm 一列取默认开编译的情况：CUDA、XPU、CPU 都只有 `native`，ROCm 在第五章第 3 节的条件下把 `aiter` 排在前面；不开编译时 CUDA、ROCm、XPU 的表变成 `vllm_c, native`；
- 颜色是来源：vLLM 主仓库里的 kernel、厂商库或领域库、主仓库之外的 kernel 包、插件、参考实现或 PyTorch。CUDA、ROCm 两行的候选来自主仓库、厂商库或领域库、PyTorch 三种来源，XPU 的 attention 来自外部包；**mycard 一行只有两种颜色：插件自己写的，和 PyTorch 或参考实现兜底的**。all-reduce 一列只画了每个平台的主路径，CUDA 上按消息大小还有 PyTorch 对称内存、FlashInfer 融合 all-reduce 等选择（见[《推理侧算子》](/inference-side-operators.html)）；
- attention 一列只有新卡没有兜底：别的平台最后都有一个 Triton 或 CPU 实现，新卡的插件后端失败就没有下一个。Triton 在 CUDA、ROCm、XPU 三个平台上都充当这一层的通用兜底（XPU 用的是 `triton==3.7.2+xpu`），一块有 Triton 后端的新卡，可以在自己的 `get_attn_backend_cls` 里返回 `TRITON_ATTN`，但这需要设备方先把 Triton 编译器移植过去。

### 3. 格式 × 平台：低比特线性层的九张候选表

格式一加进来，矩阵多一维。`vllm/model_executor/kernels/linear/__init__.py` 里按格式分了九张表，每张表按平台列候选：

| 表 | 格式 | CUDA | ROCm | XPU | CPU |
|---|---|---:|---:|---:|---:|
| `_POSSIBLE_KERNELS` | 低比特权重（W4A16 等） | 8 | 5 | 2 | 3 |
| `_POSSIBLE_INT8_KERNELS` | int8 权重与激活 | 3 | 2 | 1 | 2 |
| `_POSSIBLE_FP8_KERNELS` | FP8（按张量、按通道） | 7 | 7 | 4 | 2 |
| `_POSSIBLE_FP8_BLOCK_KERNELS` | FP8 分块 | 8 | 2 | 3 | 1 |
| `_POSSIBLE_WFP8A16_KERNELS` | FP8 权重、16 位激活 | 2 | 0 | 1 | 0 |
| `_POSSIBLE_MXFP8_KERNELS` | MXFP8 | 6 | 2 | 2 | — |
| `_POSSIBLE_NVFP4_KERNELS` | NVFP4 | 11 | 1 | — | — |
| `_POSSIBLE_MXFP6_KERNELS` | MXFP6 | 1 | 1 | — | — |
| `_POSSIBLE_MXFP4_KERNELS` | MXFP4 | 5 | 2 | 1 | — |

Table: 格式 × 平台：低比特线性层候选表的条目数（vLLM v0.28.0，「—」表示表里没有这个平台的键）

九张表一共 95 个条目、71 个不同的类。

**说明**：

- 每个平台在一种格式上能不能用、有几个选择，这张表就是答案；**插件平台不在任何一张表里**，选择函数用 `possible_kernels.get(current_platform._enum, [])` 取到空表，抛 `ValueError("Failed to find a kernel ...")`。插件要支持某种格式，就调用 `register_linear_kernel(kernel_class, PlatformEnum.OOT, kernel_type)` 往表里追加；
- ROCm 的 NVFP4 与 MXFP6、CUDA 的 MXFP6 只有一个候选，都是 `Emulation*` 类：`EmulationNvFp4LinearKernel` 的说明写着「Software emulation fallback for NVFP4 (dequant → BF16 matmul)」，`is_supported` 与 `can_implement` 都无条件返回真。**格式在硬件上没有原生 kernel 时，表尾放一个反量化再走 BF16 GEMM 的实现，保证「能跑」**；
- 表里的「0」与「—」不同：`_POSSIBLE_WFP8A16_KERNELS` 给 ROCm 和 CPU 留了空列表，注释写着「To be added」，是已知的缺口；「—」是这个平台的键根本不存在。两者在运行时的结果一样，都是报错。

### 4. 四条回退路径与代价

新卡上一个算子没有专用实现时，按层次有四条路：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：新卡上一个算子缺专用实现时的四条回退路径
flowchart TB
    O["<b>Llama 的一个算子</b>"]
    V{"vLLM 选择层里<br/>插件登记了实现吗"}
    X["<b>插件 kernel</b><br/>• provider、forward_oot、后端"]
    R["<b>① vLLM 的参考实现</b><br/>• IR 的 native、CustomOp 的 forward_native"]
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
| ① 参考实现 | RMSNorm 走 `native`，8 个原语逐个在卡上执行 | 中间结果写回 HBM 再读出；8 次 kernel 启动 | 8192 token 的 prefill：手写 kernel 读 64 MiB、写 64 MiB；8 个原语各读写一遍，中间结果是 fp32（128 MiB），合计约 1.1 GiB，约 9 倍 |
| ② 模拟实现 | NVFP4 的 `down_proj`（4096 × 14336） | 每次调用把整块权重反量化成 BF16 | 原生 kernel 读约 33 MB（4 bit 权重加 FP8 scale）；模拟实现读 33 MB、写 117 MB、矩阵乘再读 117 MB，合计约 268 MB，约 8 倍 |
| ③ 组合实现 | `_fused_rms_norm` 在新卡上拆成原语 | 同 ① | 同 ① |
| ④ CPU 回退 | RMSNorm 的 8 个原语都退回 CPU | 每个原语把输入拷到 CPU、输出拷回；每次都要等设备同步 | decode（batch 64，一次 512 KiB）：每次 RMSNorm 至少 16 次单向拷贝约 130 µs，每步 65 次约 8.5 ms；8192 token 的 prefill（一次 64 MiB）：每次约 17 ms，每步约 1.1 s |

Table: 四条回退路径的代价（按字节数估算）

**说明**：

1. ① ③ 的代价是**倍数级**的：结果一样、都在卡上，只是多读写几遍显存。功能先跑通、再按热点逐个补 kernel，是可以接受的节奏；
2. ② 的代价也是倍数级，但它把低比特格式最大的好处（decode 时少读权重字节）整个抵消了：用 NVFP4 的唯一理由是读得少，模拟实现读得比 BF16 还多；
3. ④ 的代价是**数量级**的，而且不只在带宽：每次回退都要把设备上的计算同步完才能拷数据，异步执行被打断，图捕获也做不了。prefill 一步慢到秒级，相当于不可用。**CPU 回退只适合「偶尔调用、数据很小」的算子**（形状计算、`.item()` 一类），不能落在每层都调用的路径上。

所以回退要不要报错，按代价分：① ② ③ 静默回退并留一条日志是合理的，vLLM 的 `IrOp.dispatch` 和 `Emulation*` 都是这样；④ 落在热路径上时应该报错或至少告警，OpenReg 用黑名单让 `aten::abs` 直接报错，就是这个意思。

## 七、兼容的成本

> **同一个算子在 N 个平台、M 种格式上，要维护多少实现、跑多少测试？[^q7]**

### 1. N 个平台 × M 种格式

第六章的几张表都可以按格子数算账：

- rms_norm：契约 1 份、参考实现 1 份、provider 4 个（`native`、`vllm_c`、`oink`、`aiter`）；`vllm_c` 一个 provider 背后又是三个平台各自的同名 C++ 算子（CUDA 与 ROCm 在 vLLM 的 `csrc/` 里、XPU 在 `vllm_xpu_kernels` 里）。[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)讲过的注册矩阵测试，把「每个 provider 在哪些平台上可用」写成 `expected`，与注册表里的 `actual` 逐项比较；
- attention：一个后端接口，枚举 `AttentionBackendEnum` 里登记了三十多个后端；同一个 `FLASH_ATTN` 后端在 CUDA、XPU、ROCm 上从三个不同的地方导入 `flash_attn_varlen_func`（`vllm/v1/attention/backends/fa_utils.py`：CUDA 用 vLLM 的 FlashAttention 分支，XPU 用 `vllm_xpu_kernels`，ROCm 用 AITER 的 Triton 实现）；
- 低比特线性层：9 种格式 × 4 个平台，95 个条目。每个条目要在它声明支持的平台上、它声明支持的每种配置下测正确性，再测性能。

**成本是乘出来的**：加一个平台，要为已有的每种格式决定「写原生 kernel、放模拟实现、还是留空报错」；加一种格式，要为已有的每个平台做同样的决定。没有决定的格子，就是用户第一次遇到时才发现的报错。

### 2. 硬件差异漏进框架核心的地方

理想情况下，平台差异只出现在平台对象的方法里。实际上，`vllm/` 目录下这些调用出现的行数：

| 判断 | 行数 |
|---|---:|
| `current_platform.is_rocm()` | 168 |
| `current_platform.is_cuda()` | 147 |
| `current_platform.is_xpu()` | 111 |
| `current_platform.is_cuda_alike()` | 77 |
| `current_platform.is_cpu()` | 64 |
| `current_platform.is_tpu()` | 13 |
| `current_platform.is_out_of_tree()` | 6 |

Table: vLLM v0.28.0 的 vllm/ 下各平台判断出现的行数

**说明**：

- 前几行是硬件差异漏出平台对象的地方。上一节的 `fa_utils.py` 就是一例：同一个后端文件里三个分支各导入一个实现；`dispatch_unquantized_gemm` 里也是 `if is_rocm() ... elif is_cpu() ...`。把选择写进模型文件的更多例子（ROCm 上的 MoE 共享专家融合改写了十个模型文件）见[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#七越层写法)；
- `is_out_of_tree()` 只有 6 行，分布在 `CustomOp.dispatch_forward`、并行状态里取设备名、未量化 MoE 后端选择等处。**插件平台不能被框架按名字特判**，所以它在框架里的分支最少，代价是所有插件共用同一个分支：未量化 MoE 遇到插件平台一律返回 `UnquantizedMoeBackend.OOT`，具体怎么做完全交给插件。

### 3. 每个平台一套 CI

实现之外，测试也按平台乘。vLLM v0.28.0 的 `.buildkite/` 下：

| 流水线 | 文件 | `label:` 个数 | `soft_fail: true` 个数 |
|---|---|---:|---:|
| 主流水线（NVIDIA GPU） | `test_areas/*.yaml` | 211 | 6 |
| AMD | `test-amd.yaml` | 192 | 2 |
| Intel | `intel_jobs/` 下 14 个文件 | 87 | 1 |
| CPU | `hardware_tests/cpu.yaml` | 9 | 0 |
| out-of-tree 插件 | `hardware_tests/` 下的一个文件 | 1 | 1 |

Table: vLLM v0.28.0 按硬件划分的 CI 流水线

**说明**：

- AMD 一套 192 个步骤，几乎是主流水线的一份平行拷贝。每加一个平台，CI 机器、维护这套 YAML 的人、排查只在这个平台上失败的用例，都要多一份；
- 插件平台的流水线只有一个步骤，而且 `soft_fail: true`：失败不阻塞合入。**主仓库对插件的承诺只到接口这一层**，插件文档的「Compatibility Guarantee」一节也这样写：接口会保持可用，但插件要自己保证与目标 vLLM 版本兼容，接口变化时以弃用日志通知。

### 4. 让硬件差异留在插件里的设计

把前几章的机制归纳起来，一个框架要同时对接几种形态的生态、又不让硬件差异进入核心，需要五条：

1. **契约与参考实现硬件无关，且只有一份**：IR 算子的参考实现、`CustomOp.forward_native`、PyTorch 的 `CompositeImplicitAutograd`。它们既是正确性的基准，也是任何平台的保底实现；
2. **实现的登记簿对任何来源开放**：IR provider、`register_oot`、`register_backend`、`register_linear_kernel`、PyTorch 的 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, ...)`。实现可以来自主仓库、厂商库、外部 kernel 包或插件，登记的方式相同；
3. **默认选择由平台对象给出，部署者可以覆盖**：`get_default_ir_op_priority`、`get_attn_backend_cls`、按平台分键的候选表。同一个算子在不同平台上的默认顺序可以相反（第五章第 3 节）；
4. **框架按能力查询，不按名字判断**：`supports_fp8()`、`support_static_graph_mode()`、`fp8_dtype()`，而不是 `is_rocm()`。插件平台只有 `is_out_of_tree()` 一个名字，按名字判断对它天然无效；
5. **每个缺口都有明确的结局**：要么有一个必定成功的兜底（`native`、`Emulation*`），要么尽早报错（attention 后端为空、低比特格式无候选），不让一个算子悄悄退到 CPU 上的热路径里。

这五条对应四种生态形态时的分工：

| 生态形态 | 例子 | 落在登记簿里的实现来自 | 平台对象做什么 |
|---|---|---|---|
| 厂商基础库加第三方领域库 | CUDA | vLLM 的 `csrc/`、FlashAttention 分支、FlashInfer、DeepGEMM、cuBLAS | 按 compute capability 排序 |
| 厂商提供到领域库层 | ROCm | vLLM 的 `csrc/rocm/`、AITER、hipBLASLt | 按 AITER 开关与架构排序 |
| 引擎专属 kernel 在外部包 | XPU | `vllm_xpu_kernels` 注册的同名算子 | 导入外部包，复用 `vllm_c` 这一类 provider |
| 平台整体在外部 | TPU、out-of-tree 插件 | 外部包或插件 | 插件自己的平台类 |

Table: 四种生态形态与框架的对接方式

## 八、本文小结

1. **生态形态差在厂商覆盖到哪一层、代码放在哪**：CUDA 上厂商覆盖基础库与模板，领域库由第三方填满；ROCm 的基础库与 CUDA 一一对应（PyTorch 直接复用 `cuda` 设备名和 `CUDA` 分发键），领域库层由厂商的 AITER 提供；XPU 的引擎专属 kernel 在外部包 `vllm_xpu_kernels`；TPU 连平台类都在外部包 `tpu_inference`。新卡只能落在「全部在外部包」这一形态。
2. **PyTorch 侧用 `PrivateUse1` 接入**：设备扩展注册运行时（guard、分配器、钩子）、12 个管内存的最小算子和一个全局 fallback，经 entry point 组 `torch.backends` 在 `import torch` 时自动加载；没实现的算子先拆组合实现，再退回 CPU。
3. **vLLM 侧用 `vllm.platform_plugins` 接入**：插件的探测函数返回平台类名，插件优先于内置平台，同时只能激活一个插件；插件平台的 `_enum` 是 `PlatformEnum.OOT`，框架只能判断「是不是插件」，判断不出是哪块卡。
4. **算子选择的扩展点有四个**：IR 算子用 `import_ir_kernels` 注册 provider、`get_default_ir_op_priority` 排序；`CustomOp` 用 `forward_oot` 或 `register_oot`；attention 用 `get_attn_backend_cls`；低比特线性层用 `register_linear_kernel`。前两个不覆盖时走参考实现，后两个不覆盖时报错。
5. **同一个算子的默认选择属于平台**：CUDA 开编译时 RMSNorm 默认 `native`；ROCm 在开 CUDA Graph、设置 `VLLM_ROCM_USE_AITER` 且不是 RDNA4 时把 `aiter` 排在 `native` 前；新卡没有 Inductor 后端时应该把自己的 kernel 排第一。
6. **回退分四层，代价差别很大**：参考实现、组合实现与格式模拟是倍数级的代价，可以静默回退；CPU 回退是数量级的代价，还会打断异步执行，不能落在热路径上。
7. **兼容的成本是乘出来的**：9 种格式 × 4 个平台的低比特线性层有 95 个候选条目，AMD 的 CI 有一套 192 个步骤的平行流水线；插件平台在主仓库里只有一个 soft fail 的步骤，主仓库对插件的承诺只到接口。
8. **不让硬件差异进入核心**：契约与参考实现只有一份，登记簿对任何来源开放，默认选择由平台对象给出，框架按能力查询而不按名字判断，每个缺口要么有必定成功的兜底、要么尽早报错。

## 九、自测

1. 一台机器上同时装了 `mycard` 插件包，而且有一块 NVIDIA GPU，两个探测函数都返回了类名。vLLM 会用哪个平台？如果再装一个也能探测到的插件呢？

   <details markdown="1"><summary>答案</summary>
   只有一个插件激活时用插件平台 `MyCardPlatform`：`resolve_current_platform_cls_qualname` 先看 out-of-tree 插件，正好一个就选它，不管内置平台激活了几个。两个插件同时激活时抛 `RuntimeError("Only one platform plugin can be activated ...")`。
   </details>

2. 新卡插件只覆盖了 `get_attn_backend_cls` 和 `check_and_update_config`，没有覆盖 `get_default_ir_op_priority`。开编译、bf16 下，Llama 第一层的 RMSNorm 走哪个实现？部署者在 `ir_op_priority` 里写 `rms_norm=vllm_c` 会怎样？

   <details markdown="1"><summary>答案</summary>
   走 `native`：`Platform.get_default_ir_op_priority` 的默认值对所有 IR 算子都是 `["native"]`。写 `vllm_c` 后装表前是 `vllm_c, native`，但 `vllm_c` 的 `supported` 是 `CUDA_ALIKE or is_xpu()`，在插件平台上为假，装表时被去掉，装好的表仍是 `native`。
   </details>

3. ROCm 平台上设置了 `VLLM_ROCM_USE_AITER=1`，用 `--enforce-eager` 启动。`rms_norm` 的默认优先级表是什么？去掉 `--enforce-eager` 后呢（不是 RDNA4）？

   <details markdown="1"><summary>答案</summary>
   `--enforce-eager` 把编译模式设成 `NONE`、`cudagraph_mode` 设成 `NONE`：默认表是 `vllm_c, native`，`aiter` 不进表。去掉之后开编译、开 CUDA Graph，`VLLM_ROCM_USE_AITER_RMSNORM` 默认为真，默认表是 `aiter, native`。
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
   RMSNorm 是 IR 算子，契约里有一份用 PyTorch 原语写成的参考实现，装表规则保证表尾总有 `native`，任何平台都能退到它。attention 没有参考实现：`Platform.get_attn_backend_cls` 默认返回空字符串，选择器拿到空字符串就抛 `ValueError`。attention 的实现依赖 KV cache 布局和每步的元数据，这两样都由后端定义，框架给不出一个通用的兜底。
   </details>

7. 在 8192 token 的 prefill 里，新卡的 RMSNorm 如果 8 个原语全部退回 CPU，按 PCIe 5.0 x16 单向 64 GB/s 估算，一步的 65 次 RMSNorm 光拷贝要多久？这说明什么？

   <details markdown="1"><summary>答案</summary>
   一次输入 8192 × 4096 × 2 字节 = 64 MiB，单向拷贝约 1.05 ms；8 个原语各拷进拷出一次，一次 RMSNorm 约 16.8 ms，65 次约 1.1 s。这还不算 CPU 计算和每次回退前的设备同步。CPU 回退的代价是数量级的，不能落在每层都调用的算子上，这类算子要么写设备 kernel，要么在回退黑名单里直接报错。
   </details>

[^q0]: 插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退及其黑名单、`torch.distributed` 进程组后端，经 `torch.backends` 组自动加载）；vLLM 的平台类（`PlatformEnum.OOT`、`device_type`、`dispatch_key`、worker、通信类，经 `vllm.platform_plugins` 组发现）；算子实现与默认选择（`import_ir_kernels` 里注册的 provider、`get_default_ir_op_priority` 给的默认优先级、`get_attn_backend_cls` 返回的 attention 后端、`register_oot` 替换的 `CustomOp`、`register_linear_kernel` 登记的低比特 kernel）；覆盖矩阵里的缺口与回退定义（哪些格子走参考实现、哪些报错）。不该碰的：算子契约与参考实现（`vllm/ir/ops/`、容忍度表）、模型代码、调度器与 KV cache 管理、其他平台的优先级表。需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。详见[第五章](#五贯穿例子让-llama-的-rmsnorm-与-attention-在新卡上跑起来)。
[^q1]: 用一份硬件无关的契约加开放的登记簿加平台给的默认选择。契约与参考实现（IR 算子的 `native`、`CustomOp.forward_native`、PyTorch 的组合实现）只有一份，同时是正确性基准和任何平台的保底；实现的登记簿（IR provider、`register_oot`、attention 的 `register_backend`、`register_linear_kernel`、`TORCH_LIBRARY_IMPL`）不关心实现来自主仓库、厂商库、外部 kernel 包还是插件；默认顺序由平台对象给出，部署者可以覆盖。四种形态由此对接：CUDA 的实现来自 vLLM `csrc/` 与第三方领域库，ROCm 的来自 `csrc/rocm/` 与厂商的 AITER，XPU 的来自外部包 `vllm_xpu_kernels` 注册的同名算子，TPU 和插件连平台类都在外部。框架按能力查询（`supports_fp8()` 等）而不按名字判断，每个缺口要么有必定成功的兜底，要么尽早报错。详见[第七章第 4 节](#4-让硬件差异留在插件里的设计)。
[^q2]: CUDA：GEMM 走 `F.linear` 到 cuBLAS / cuBLASLt，attention 是 vLLM 维护的 FlashAttention 分支与 FlashInfer，小算子在 `vllm._C_stable_libtorch`，通信是 NCCL 加 custom all-reduce，领域库与模板有 CUTLASS v4.4.2、FlashInfer 0.6.16.post3 等。ROCm：设备名与分发键都借用 `cuda` / `CUDA`，GEMM 是 vLLM 的 skinny GEMM、少数形状的 AITER Triton GEMM，其余 hipBLASLt；attention 是 vLLM 的 `ROCM_ATTN`、AITER 与 Triton；通信是 RCCL；领域库层由厂商的 AITER v0.1.19 提供。XPU：分发键 `XPU`，vLLM 层的 kernel 全部来自外部包 `vllm_xpu_kernels` 0.1.13.2，通信 xccl。TPU：平台类与 kernel 都在外部包 `tpu-inference` 0.26.0。CPU：vLLM 自己的 `csrc/cpu`、oneDNN、可选的 zentorch，通信 gloo。详见[第二章](#二生态形态各层算子由谁提供)。
[^q3]: 先实现 PyTorch v2.14.0 接入文档列出的 12 个最小算子：`empty.memory_format`、`empty_strided`、`as_strided`、`view`、`_reshape_alias`、`resize_`、`_copy_from`、`_copy_from_and_resize`、`_local_scalar_dense` 和三个 `set_` 重载，都是分配、视图与拷贝，再注册一个全局 fallback（通常是 `at::native::cpu_fallback`）。其余算子在新卡上的去向：有 `PrivateUse1` 实现就用；没有但有 `CompositeImplicitAutograd` 组合实现，就拆成原语再分发；都没有就走 fallback，把参数拷到 CPU、跑 CPU kernel、把结果拷回。视图算子不能回退。之后按热点补 `addmm`、`mm`、`silu`、`mul` 这类每步都调用的算子。详见[第三章第 3 节](#3-最小算子集合与-cpu-回退)。
[^q4]: 靠 Python 的 entry point。插件包在元数据里声明属于 `vllm.platform_plugins` 组，值是一个探测函数；第一次访问 `current_platform` 时，`resolve_current_platform_cls_qualname` 调用五个内置探测函数和所有插件的探测函数，返回类名的算激活。正好一个插件激活就用它（优先于内置平台），两个以上报错；没有插件时用唯一激活的内置平台，都没有时用 `UnspecifiedPlatform`。类名经 `resolve_obj_by_qualname` 实例化后缓存在模块变量里。`current_platform` 惰性解析，是为了让插件能先 `from vllm.platforms import Platform` 继承它。详见[第四章第 1 节](#1-entry-point-与-current_platform-的解析)。
[^q5]: 默认走 `native`：`Platform.get_default_ir_op_priority` 的默认值对所有 IR 算子都是 `["native"]`，而 `vllm_c` 只对 CUDA、ROCm、XPU 声明可用。要换成新卡的 kernel，覆盖平台类的两个方法：`import_ir_kernels`（先调父类导入 `vllm.kernels`，再导入用 `ir.ops.rms_norm.register_impl("mycard", ...)` 注册 provider 的模块）和 `get_default_ir_op_priority`（返回 `rms_norm=["mycard", "native"]`）。新卡没有 Inductor 后端时手写 kernel 应排第一；有的话，要像 ROCm 那样比较融合后的 `native` 与手写 kernel，ROCm 在开 CUDA Graph、`VLLM_ROCM_USE_AITER` 与 `VLLM_ROCM_USE_AITER_RMSNORM` 为真且不是 RDNA4 时把 `aiter` 排在前面。详见[第五章第 3 节](#3-rmsnorm注册-provider给出默认优先级)。
[^q6]: 四条：① vLLM 的参考实现（IR 的 `native`、`CustomOp.forward_native`），② 低比特格式的模拟实现（`Emulation*`，反量化到 BF16 再 GEMM），③ PyTorch 的 `CompositeImplicitAutograd` 组合实现，④ PyTorch 的 `cpu_fallback`。按 Llama-3-8B 估算：①③ 多读写几遍显存，约为手写 kernel 的数倍；② NVFP4 的 `down_proj` 读写约 268 MB 对 33 MB，约 8 倍，抵消了低比特格式少读字节的意义；④ 每次把张量拷到 CPU 再拷回，8192 token 的 prefill 里一次 RMSNorm 光拷贝约 17 ms，每步约 1.1 s，还会打断异步执行与图捕获，是数量级的代价。①②③ 可以静默回退留日志，④ 落在热路径上应报错。attention 没有可退的参考实现，选择落空直接报错。详见[第六章第 4 节](#4-四条回退路径与代价)。
[^q7]: 按格子数乘。rms_norm 是 1 份契约、4 个 provider，`vllm_c` 背后又是 CUDA、ROCm、XPU 三份同名 C++ 算子；同一个 `FLASH_ATTN` 后端在三个平台上从三个地方导入 kernel；低比特线性层 9 种格式 × 4 个平台，九张表共 95 个条目、71 个类，其中有空列表（「To be added」）和只有模拟实现的格子。测试同样按平台乘：主流水线 211 个步骤，AMD 另有 192 个步骤的平行流水线，插件平台只有一个 soft fail 的步骤。加一个平台要为每种格式做一次「原生、模拟还是报错」的决定，加一种格式要为每个平台做一次。详见[第七章](#七兼容的成本)。
