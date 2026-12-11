---
layout: post
series: operator-engineering
title: "算子工程（06）：算子库的分层与归属"
subtitle: "Layering and Ownership of Operator Libraries: Vendor, Domain, Framework and Engine"
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, FlashInfer, Architecture, AI-Infra]
catalog: true
---

[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)把一步训练和一步推理的两张来源表逐行对齐，回答了训练和推理的算子在哪里共享、在哪里分叉。这一篇换一个角度看同样的两张表：每一格的算子由哪个库提供，那个库归谁维护、多久发一次版，上层又通过什么接口用它。

例子贯穿全篇：vLLM v0.28.0 在两块 H100 上以 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多块卡上，按行切分的线性层算完要做一次 all-reduce，把各卡的部分和加起来。")=2 服务 Llama 3 8B（bf16，其余全用默认配置），跑一步 decode。这一步里：

- 五个投影（QKV、O、gate_up、down、lm_head）经 `F.linear` 调 [cuBLAS](# "tip: CUDA Basic Linear Algebra Subroutines，NVIDIA 的稠密线性代数库，随 CUDA 工具包发布，闭源。cuBLASLt 是它的轻量接口，支持更多融合与数据类型。")；
- attention 来自 vLLM 组织维护的 FlashAttention 分支，KV 写入来自 vLLM 自己的 CUDA kernel；
- RoPE 和 SiluAndMul 由 PyTorch 的编译器 Inductor 现场生成 Triton kernel；
- 每次 all-reduce 连同它后面的加残差和 RMSNorm，被换成 FlashInfer 的一个融合 kernel；采样也交给 FlashInfer；
- logits 在两张卡之间做 all-gather，走 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库，提供 all-reduce、all-gather 等多卡通信原语，开源。")。

这些库分属四个维护方，发版间隔从两周到将近四个月不等。本文的核心问题是：

> **算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？[^q0] 一步训练与一步推理两张来源表里的每一格，分别属于哪一层、由谁维护？[^q1] 框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？[^q2]**

> **分层看的不是算子算什么，而是它的代码归谁维护、随哪个发版单位交付、被多少个使用方共享。同一个 RMSNorm，换一个配置就落到另一层。**

## 一、总览

本文按**先立层，再归位，再看层与层之间的接口**来组织。第二章用「作用范围」定义四层，并把写 kernel 的工具链单列为与分层正交的一维；第三章拿一步 decode 和一步训练逐个算子归位，看到同一个算子会随配置换层；第四章用各库的 tag 日期算发版节奏，看下层的版本怎样沿依赖传到引擎；第五章看层与层之间的契约写成什么形式、在什么时候被检查；第六章回到组织：正确性和性能的承诺签在哪一层。一个新算子该放进哪一层，判据是[《算子的放置判据》](/operator-placement-criteria.html)的内容，本文只把层立起来。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先立层，再归位，再看层间的节奏与契约
flowchart TB
    subgraph GL["立层与归位（第二、三章）"]
        direction TB
        C2["<b>四层与正交的工具链（第二章）</b><br/>• 按作用范围分四层：厂商库、领域库、框架、引擎<br/>• 依赖只指向作用范围更大的层<br/>• CUTLASS、Triton 是与分层正交的工具链"]
        C3["<b>逐算子归属（第三章）</b><br/>• 一层 decoder 的十个步骤分属四层<br/>• 同一个 RMSNorm 随配置落在三层<br/>• torchtitan 与 Megatron-LM 的两种分层"]
        C2 -- "用四层给真实算子归位" --> C3
    end
    subgraph GB["层与层的关系（第四、五章）"]
        direction TB
        C4["<b>维护者与发版节奏（第四章）</b><br/>• 用 tag 日期算发版间隔：从 16 周到 2 周<br/>• NCCL 经两次钉版本，到 vLLM 时已发布 178 天"]
        C5["<b>层间契约（第五章）</b><br/>• 四种形式：wheel 版本、运行时探测、C ABI、Python API<br/>• 契约在安装、构建、加载、调用时被检查"]
        C4 -- "节奏不同的库靠什么对接" --> C5
    end
    C6["<b>组织边界（第六章）</b><br/>• 正确性基准：PyTorch 原生实现<br/>• 性能承诺：契约层上自动执行的固定基准"]
    C3 -- "归到的库各自按什么节奏变" --> C4
    C5 -- "契约由哪些团队来签" --> C6
    classDef def fill:#fff3e0,stroke:#b45309
    classDef run fill:#e3f2fd,stroke:#1565c0
    classDef org fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 def
    class C4,C5 run
    class C6 org
```

**说明**：

- **立层 ① 四层与正交的工具链**：按作用范围分四层，依赖只指向作用范围更大的层；CUTLASS、Triton 是与分层正交的工具链（[第二章](#二四层与正交的工具链)）。
- **立层 ② 逐算子归属**：拿一步 decode 和一步训练逐个算子归位，同一个 RMSNorm 随配置落在三层（[第三章](#三逐算子归属一步-decode-与一步训练)）。
- **层间 ① 维护者与发版节奏**：用各库的 tag 日期算发版间隔，看下层的版本怎样沿依赖传到引擎（[第四章](#四各层的维护者与发版节奏)）。
- **层间 ② 层间契约**：节奏不同的库靠 wheel 版本、运行时探测、C ABI、Python API 四种契约对接，分别在安装、构建、加载、调用时被检查（[第五章](#五层间的契约签成什么形式)）。
- **组织边界**：算法、框架、kernel 团队与硬件厂商之间，正确性与性能的承诺写在哪一层、由谁验收（[第六章](#六组织边界正确性与性能的承诺签在哪一层)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四层与正交的工具链 | 按作用范围分层<br/>依赖只指向作用范围更大的层<br/>工具链是正交的一维 |
| 三 | 逐算子归属 | 一步 decode 的算子来源<br/>同一个 RMSNorm 落在三层<br/>一步训练的两种分层 |
| 四 | 维护者与发版节奏 | 用 tag 日期算发版间隔<br/>下层的版本经上层钉版本才到达引擎<br/>节奏差决定改动要等多久 |
| 五 | 层间的契约 | 四种契约形式<br/>厂商库与框架：精确的 wheel 版本<br/>引擎直接签 C ABI：pynccl<br/>领域库与上层：Python API 加版本约束<br/>框架与引擎：精确版本加 stable ABI 审计<br/>契约在什么时候被检查 |
| 六 | 组织边界 | 四类团队与三条边界<br/>正确性基准：先用 PyTorch 原生实现跑通<br/>性能承诺：写在契约层，用固定基准验收 |
| 七 | 本文小结 |  |
| 八 | 自测 | 7 道题 |

Table: 本文的章节安排

## 二、四层与正交的工具链

### 1. 按作用范围分层

一个库里的算子服务多少使用方，叫它的**作用范围**。四层按作用范围从大到小排：

| 层 | 作用范围 | 代表库与版本 | 维护者 | 交付形式 |
|---|---|---|---|---|
| 硬件厂商库 | 一种硬件上的全部软件 | cuBLAS / cuBLASLt（CUDA 13.0.3 工具包）<br/>cuDNN 9.20.0.48<br/>NCCL 2.29.7 | 硬件厂商（这里是 NVIDIA） | 二进制；pip 上是 `nvidia-*`、`cuda-toolkit` 这类 wheel。cuBLAS、cuDNN 闭源，NCCL 开源 |
| 独立领域库 | 多个框架、多个引擎 | FlashInfer 0.6.18<br/>FlashAttention（含 vLLM 的分支）<br/>DeepGEMM<br/>Transformer Engine（TE）v2.18 | 领域团队或社区：FlashInfer 团队、Dao-AILab、DeepSeek、NVIDIA 的 TE 团队 | 自己的 wheel（可带 JIT 编译），或被上层按 commit 拉源码编进自己的二进制 |
| 框架与编译器 | 一个框架上的全部模型 | PyTorch：ATen、SDPA、FlexAttention、Inductor | PyTorch 团队 | `torch` wheel；Inductor 生成的 kernel 在用户机器上现场编译 |
| 引擎专属 | 一个引擎 | vLLM 的 `csrc`（`_C`、`_C_cache_ops`、`_C_custom_ar`）<br/>SGLang 的 `sglang-kernel` 0.4.6.post1<br/>Megatron-LM 的 `megatron/core/fusions/` | 各引擎的维护者 | 随引擎的 wheel 发布 |

Table: 算子库的四层（厂商库版本取 PyTorch 2.13.0 的 CUDA 13.0 wheel 所钉的版本）

表里厂商库的三个版本，是 vLLM v0.28.0 与 SGLang v0.5.19 都钉住的 PyTorch 2.13.0、按 CUDA 13.0 构建的 wheel 声明的依赖，第五章第 2 节会看到它们写在哪里。

![四层算子库与正交的工具链（vLLM v0.28.0、SGLang v0.5.19、Megatron-LM core_v0.18.0 一侧的真实版本）](/img/in-post/operator-library-layering-and-ownership-four-layers.svg)

**说明**：

- 四条横带是四层，越往下作用范围越大。每个方框是一个真实的库，写的是本系列锚点钉住的版本；
- 右侧竖栏是写 kernel 用的工具链，按横带对齐：**每一层都在用 CUTLASS，用的却不是同一个版本**，这一点在本章第 3 节展开；
- 引擎专属一层里，SGLang 的 `sglang-kernel` 放在 SGLang 仓库的 `python/sglang/kernels/aot` 目录下，却是一个单独发版的 wheel（版本 0.4.6.post1，作者写的是「SGLang Kernel Team」）。它仍然只服务 SGLang，作用范围决定它属于引擎专属，而不是独立领域库。

**分层的依据是作用范围、维护者和发版单位，不是技术栈**。一个库用不用 CUTLASS、是不是开源、是 C++ 还是 Python，都不改变它在哪一层。

### 2. 依赖只指向作用范围更大的层

四层之间的依赖有一个方向：**作用范围小的依赖作用范围大的，反过来不行**。厂商库不知道 PyTorch 的存在；框架不依赖任何引擎；引擎可以越过中间两层直接用厂商库（第五章第 3 节的 pynccl 就是这样）。

领域库与框架之间看起来有双向的依赖：FlashInfer 的 `requirements.txt` 列了 `torch`，它的 Python 函数接受 `torch.Tensor`；PyTorch 反过来把上游 FlashAttention 作为 `third_party/flash-attention` 子模块，在 `aten/src/ATen/CMakeLists.txt` 里把它的 `.cu` 文件编进 ATen。仔细看两边的方式，方向其实是一致的：

```cpp title="csrc/flashinfer_norm_binding.cu：FlashInfer 导出 RMSNorm 的方式（v0.6.18，节选）"
#include "tvm_ffi_utils.h"

void rmsnorm(TensorView out, TensorView input, TensorView weight,
             double eps, bool enable_pdl);
void fused_add_rmsnorm(TensorView input, TensorView residual,
                       TensorView weight, double eps, bool enable_pdl);

// !ref tvm-export +1
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm, rmsnorm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_add_rmsnorm, fused_add_rmsnorm);
```

节选只留了 RMSNorm 的两个函数（源文件里还有 LayerNorm、Gemma RMSNorm 等八个），两个声明按排版重新折了行。

**说明**：

- FlashInfer 的 C++ / CUDA 代码通过 [TVM FFI](# "tip: Apache TVM 项目拆出来的一套跨语言调用接口（apache-tvm-ffi 包）：用 C 风格的函数签名和 DLPack 张量视图在 C++ 与 Python 之间传递张量，不依赖任何深度学习框架的 C++ 类型。") [导出函数](#tvm-export)，参数是 `TensorView`，不是 PyTorch 的 `at::Tensor`。v0.6.18 的 `csrc` 与 `include` 目录里，没有一个文件包含 `torch/`、`ATen/` 或 `c10/` 头文件；
- 所以 FlashInfer 编出来的 `.so` 不链接 libtorch，`requirements.txt` 里的 `torch` 也不写版本：kernel 核心不依赖框架，只有 Python 这一层薄薄的绑定把 `torch.Tensor` 转成张量视图；
- TE 是同一个结构：核心库 `libtransformer_engine` 的头文件 `transformer_engine/common/include/transformer_engine/normalization.h` 用 `extern "C"` 包住 `nvte_rmsnorm_fwd` 等函数，PyTorch 绑定 `transformer_engine_torch` 与 JAX 绑定 `transformer_engine_jax` 都调用这组 C 函数。

PyTorch 编进 ATen 的 FlashAttention，是另一种情况：**代码属于领域库，交付属于框架**。PyTorch 按 commit 钉住上游源码（v2.14.0 钉的是 `14c3779`），不维护自己的分支，编出来的 kernel 随 `torch` wheel 发布，修 bug 要等上游修好、PyTorch 再改子模块指针。vLLM 构建进自己 wheel 的 FlashAttention 分支也属于这种「领域库的代码、上层的交付」，区别是 vLLM 在 `vllm-project/flash-attention` 维护着自己的分支。两种做法的取舍是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的内容。

### 3. 工具链是正交的一维

CUTLASS、Triton、CuTe DSL 这类东西本身不放任何算子，它们是写 kernel 的工具，任何一层都可以用。四层的库各自钉了自己的版本：

| 库（层） | CUTLASS | Triton 与 Python DSL |
|---|---|---|
| vLLM v0.28.0（引擎专属） | v4.4.2（`CMakeLists.txt` 的 `CUTLASS_REVISION`） | 运行用 `torch` 带来的 Triton；`triton_kernels` 取自 Triton v3.5.1 源码；`nvidia-cutlass-dsl[cu13]==4.6.2` |
| `sglang-kernel` 0.4.6.post1（引擎专属） | `57e3cfb`（2025-09-16 的提交） | `triton_kernels` 取自 Triton v3.7.1 源码 |
| PyTorch 2.13.0（框架与编译器） | v4.4.2（`third_party/cutlass`） | Triton 3.7.1（`.ci/docker/triton_version.txt`） |
| PyTorch 2.14.0（框架与编译器） | v4.6.1 | Triton 3.8.0 |
| FlashInfer v0.6.18（独立领域库） | `b46b16d`（2026-04-21 的提交） | `nvidia-cutlass-dsl>=4.6.2a0` |
| TE v2.18（独立领域库） | `57e3cfb`（2025-09-16 的提交） | — |

Table: 各库钉住的 kernel 工具链版本

一个 vLLM v0.28.0 进程里，同时装着按 CUTLASS v4.4.2 编的 vLLM 扩展和按另一个 CUTLASS 提交编的 FlashInfer kernel，这不冲突，而 `nvidia-cutlass-dsl` 却必须统一。差别在工具链被消费的方式：

- **编译期消费的工具链可以各钉各的**：CUTLASS 是只有头文件的 C++ 模板库，模板在各库自己的编译单元里展开，编进各自的 `.so`，运行时不存在一个「CUTLASS 库」需要加载；
- **运行期消费的工具链一个环境只能有一个版本**：Triton 和 CuTe DSL 是 Python 包，kernel 在用户机器上由它们现场生成和编译。同一个环境只能装一个 `triton`、一个 `nvidia-cutlass-dsl`，所以 vLLM 与 SGLang v0.5.19 都钉 `nvidia-cutlass-dsl[cu13]==4.6.2`，Triton 的版本则由 `torch` 决定。

**归属与生成方式也是正交的**。Megatron-LM 的 `swiglu`（Llama 没有 bias，走 `SwiGLUFunction`，前向调用的就是它）写在 `megatron/core/fusions/fused_bias_swiglu.py`，由 Megatron 维护，属于引擎专属；但它的函数用 `@jit_fuser` 装饰，`megatron/core/jit.py` 在 PyTorch ≥ 2.2 时把 `jit_fuser` 设成 `torch.compile`，最终跑的是 Inductor 生成的 Triton kernel。**谁维护定义决定层，谁生成代码只是工具链。**

### 4. 小结

- 四层按作用范围从大到小：硬件厂商库、独立领域库、框架与编译器、引擎专属；
- 依赖只指向作用范围更大的层；领域库靠 C ABI 的核心加薄绑定做到不依赖框架；
- 工具链与分层正交：编译期消费的（CUTLASS）各钉各的，运行期消费的（Triton、CuTe DSL）一个环境只能有一个版本。

## 三、逐算子归属：一步 decode 与一步训练

### 1. 一步 decode 的算子来源

回到开头的例子：vLLM v0.28.0，两块 H100，TP=2，Llama 3 8B（隐藏维度 4096），bf16。vLLM 的默认优化级别是 `-O2`：开 Inductor 编译，`custom_ops` 为 `none`（`CustomOp` 一律走 `forward_native`）。为了看清配置怎样改变归属，表里并列了另外两种配置：

| 计算 | 默认（`-O2`，TP=2） | 默认（`-O2`），TP=1 | `--enforce-eager`，TP=2 |
|---|---|---|---|
| 嵌入 | ATen 的 `embedding` | 同左 | 同左 |
| 五个投影 | `F.linear` → cuBLAS | 同左 | 同左 |
| RoPE | Inductor 生成的 Triton kernel | 同左 | vLLM 的 `_C.rotary_embedding` |
| KV 写入 | vLLM 的 `_C_cache_ops.reshape_and_cache_flash` | 同左 | 同左 |
| attention | vLLM 的 FlashAttention 分支：`flash_attn_varlen_func` | 同左 | 同左 |
| all-reduce + 加残差 + RMSNorm | FlashInfer 的 `allreduce_fusion`（一个融合 kernel） | 没有 all-reduce；加残差与 RMSNorm 由 Inductor 生成 | vLLM 的 custom all-reduce + vLLM 的 `_C.fused_add_rms_norm` |
| SiluAndMul | Inductor 生成的 Triton kernel | 同左 | vLLM 的 `_C.silu_and_mul` |
| logits 汇集 | all-gather → NCCL | 没有 | 同左列一 |
| 采样（top-k / top-p） | FlashInfer 的 `top_k_top_p_sampling_from_logits` | 同左 | 同左 |

Table: 一步 decode 的算子来源：三种配置（vLLM v0.28.0，H100，Llama 3 8B，bf16）

把默认配置这一列的一层 decoder 按层排开，执行在四层之间来回跳：

![默认配置下一层 decoder 的 decode 步在四层之间的跳转（vLLM v0.28.0，H100，TP=2）](/img/in-post/operator-library-layering-and-ownership-decode-hops.svg)

**说明**：

- 一层 decoder 的十个步骤里，硬件厂商库占四步（四个投影），独立领域库占三步（attention 和两次融合的 all-reduce + 加残差 + RMSNorm），框架与编译器占两步（RoPE、SiluAndMul），引擎专属只占一步（KV 写入）；
- 引擎自己写的 kernel 只剩一个，但它是唯一读写 vLLM 分页 KV 布局的那一个。哪些算子留在引擎、为什么，是[《算子的放置判据》](/operator-placement-criteria.html)用「与引擎私有状态的耦合」来回答的；
- 32 层每层都这样跳一遍，层外还有嵌入（框架）、lm_head（厂商）、logits 汇集（厂商）和采样（领域库）。

### 2. 同一个 RMSNorm 落在三层

表里最值得看的一行是 RMSNorm。[《一个算子的构成》](/anatomy-of-an-operator.html)讲过，开编译时 `rms_norm` 的默认优先级是 `["native"]`，由 Inductor 融合生成 kernel；不开编译时是 `["vllm_c", "native"]`，调 vLLM 自己的 CUDA kernel。TP=2 时还有第三种：vLLM 的编译 pass `AllReduceFusionPass` 在 IR lowering 之前，把「all-reduce 后面紧跟一个 RMSNorm」的子图整个换掉。

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern（v0.28.0，节选）"
def pattern(residual, input, weight):
    # !ref pat +4
    allreduce_output = tensor_model_parallel_all_reduce(input)
    rms, residual = vllm.ir.ops.fused_add_rms_norm(
        allreduce_output, residual, weight, self.epsilon
    )
    return rms, residual

def replacement(residual, input, weight):
    # !ref rep +6
    allreduce = auto_functionalized(
        flashinfer_trtllm_fused_allreduce_norm,
        allreduce_in=input,
        residual=residual,
        rms_gamma=weight,
        pattern_code=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        ...
    )
    return allreduce[1], allreduce[2]
```

节选去掉了类型注解和几个为空的量化参数。

**说明**：

- [模式](#pat)是两个算子：一次 all-reduce，接一个带残差的 IR 算子 `fused_add_rms_norm`。o_proj 与 down_proj 之后的 all-reduce，后面都紧跟一次加残差的 RMSNorm，每层两处都能匹配上；同一个文件里的 `AllReduceRMSNormPattern` 匹配嵌入之后那次 all-reduce 和第一层不带残差的 RMSNorm；
- [替换](#rep)成一个调用 FlashInfer `flashinfer.comm.allreduce_fusion` 的自定义算子，三步合成一个 kernel，RMSNorm 的 IR 算子在 lowering 之前就从图里消失了，优先级表根本没有机会被查。

这个 pass 只在 `-O2` 及以上、并且 `enable_allreduce_rms_fusion` 返回真时打开。它的条件写在 `vllm/config/vllm.py`：

```python title="vllm/config/vllm.py：enable_allreduce_rms_fusion 的 CUDA 分支（v0.28.0，节选）"
return (
    cfg.parallel_config.tensor_parallel_size > 1
    and current_platform.is_cuda()
    and has_flashinfer()
    and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability(90)
    )
)
```

还有一个大小上限：`FI_ALLREDUCE_FUSION_MAX_SIZE_MB` 按 compute capability 和 TP 大小给出能走融合的最大张量。H100（capability 9.0）上 TP=2 是 64 MiB，TP=4 是 2 MiB，TP=8 是 0.5 MiB（源码注释写作 MB，换算用的是 1024 × 1024）。换算成 token 数，一个 token 的隐藏状态是 4096 × 2 字节 = 8 KiB：

| TP | 上限 | 最多能融合的 token 数 | batch 64 的 decode | batch 128 的 decode |
|---:|---:|---:|---|---|
| 2 | 64 MiB | 8192 | 融合，FlashInfer | 融合，FlashInfer |
| 4 | 2 MiB | 256 | 融合，FlashInfer | 融合，FlashInfer |
| 8 | 0.5 MiB | 64 | 融合，FlashInfer | 不融合：all-reduce 由 vLLM 的通信层按大小另选实现，RMSNorm 由 Inductor 生成 |

Table: H100 上 all-reduce 与 RMSNorm 融合的大小上限（Llama 3 8B，bf16）

`_set_compile_ranges` 会把这个 token 数加进编译区间的端点，所以超过上限的 batch 落在另一个编译区间里，那个区间的图不做这次替换。

于是同一块 H100 上的同一个 RMSNorm，按配置落在三层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上一次 RMSNorm 按配置落到哪一层（vLLM v0.28.0）
flowchart TB
    S["<b>post_attention_layernorm(x, residual)</b>"] --> O{"开编译吗"}
    O -- "否：--enforce-eager" --> E["<b>引擎专属</b><br/>• vllm_c provider<br/>• torch.ops._C.fused_add_rms_norm"]
    O -- "是" --> T{"优化级别 ≥ -O2、TP > 1 且装了 FlashInfer 吗"}
    T -- "否" --> F["<b>框架与编译器</b><br/>• native provider<br/>• Inductor 生成的 Triton kernel"]
    T -- "是" --> M{"本批 token 数 ≤ 融合上限吗"}
    M -- "否" --> F
    M -- "是" --> D["<b>独立领域库</b><br/>• FlashInfer 的 allreduce_fusion<br/>• 和前面的 all-reduce 融成一个 kernel"]
    classDef eng fill:#fde7e9,stroke:#c62828
    classDef fw fill:#e3f2fd,stroke:#1565c0
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    class E eng
    class F fw
    class D dom
```

**说明**：

- 三种结果用的是同一份契约：`vllm/ir/ops/layernorm.py` 里的参考实现。变的只是哪一层的代码在执行；
- **归属要按调用点和配置说**。「vLLM 的 RMSNorm 归谁维护」没有唯一答案；「H100、TP=2、默认配置、batch 64 时那次 RMSNorm」才有：FlashInfer 团队；
- 这也是为什么出了数值问题、性能问题，第一步总是确认那一次调用实际跑的是哪个实现：vLLM 的 `VllmIRLoweringPass` 把选中结果记在 `selected_impls` 里，`AllReduceFusionPass` 结束时在 debug 日志里记下替换了几处。怎样观测选择结果，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

### 3. 一步训练的两种分层

训练锚点表（详见[《训练侧算子》](/training-side-operators.html)）按层归位：

| 计算 | PyTorch 原生：torchtitan v0.3.0 | 层 | Megatron-LM core_v0.18.0 + TE v2.18 | 层 |
|---|---|---|---|---|
| 归一化 | ATen 的 `_fused_rms_norm` | 框架 | TE 的 `TELayerNormColumnParallelLinear`（和 QKV 投影融在一起） | 领域库 |
| 投影 | `nn.Linear` → cuBLAS | 厂商 | TE 内部的 GEMM → cuBLASLt | 领域库调厂商 |
| attention | FlexAttention：`torch.compile` 生成 Triton kernel；或 SDPA | 框架 | TE 的 `TEDotProductAttention`：FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现三选一 | 领域库 |
| MLP 激活 | ATen 的逐元素 kernel | 框架 | `swiglu`（`torch.compile` 生成） | 引擎 |
| 损失 | `F.cross_entropy` | 框架 | `fused_vocab_parallel_cross_entropy` | 引擎 |
| 优化器 | PyTorch 的 `AdamW`（`fused` 实现） | 框架 | TE 的 `FusedAdam` → Apex 的 `FusedAdam` → PyTorch 的 `AdamW` | 领域库 → 领域库 → 框架 |
| 通信 | `torch.distributed` → NCCL | 厂商 | `torch.distributed` → NCCL | 厂商 |

Table: 一步训练的算子归属：PyTorch 原生与 Megatron-LM + TE

**说明**：

- **两种训练做法是两种分层策略**：torchtitan 几乎把一切放在框架层，PyTorch 一升级它就拿到全部改进；Megatron-LM 把最重的三块（归一化加投影、attention、优化器）交给 TE，自己留下 SwiGLU、词表切分的交叉熵这类融合，`megatron/core` 下有 33 个文件导入 TE；
- SDPA 这一格要拆开看：SDPA 的后端选择在框架层，它选中的 cuDNN 后端在厂商层，FlashAttention 后端是第二章第 2 节说的「领域库的代码、框架的交付」；
- Apex 是 NVIDIA 维护的 PyTorch 扩展库，被多个训练框架使用，归独立领域库。Megatron 的优化器三级回退，前两级都在领域库，最后一级才回到框架。

### 4. 小结

- 默认配置下一层 decoder 的十个步骤分属四层，相邻两步之间九次换层，引擎自己的 kernel 只剩 KV 写入；
- 同一个 RMSNorm 按配置落在引擎、框架、领域库三层，归属要按调用点和配置说；
- torchtitan 与 Megatron-LM 是两种分层策略：一个几乎全在框架层，一个把重算子交给领域库 TE。

## 四、各层的维护者与发版节奏

> **vLLM v0.28.0 跑起来用的 NCCL 是哪个版本、哪天发布的？[^q3]**

### 1. 用 tag 日期算发版间隔

下表取每个库最近几个版本线 tag 所指提交的日期（UTC），算相邻两个版本的间隔。cuBLAS、cuDNN 闭源，没有公开的 git tag，厂商层用开源的 NCCL 代表；GitHub Release 的发布日可能比 tag 的提交日晚几天（TE v2.18 的 Release 在 2026-08-14 发布，tag 指向 08-04 的提交）。

| 库（层） | 最近的版本与日期 | 相邻间隔（天） | 平均间隔 |
|---|---|---|---:|
| NCCL（厂商） | 2.28.3（2025-09-02）<br/>2.29.2（2025-12-24）<br/>2.30.3（2026-04-15）<br/>2.31.2（2026-08-11） | 113、112、118 | 约 16 周 |
| PyTorch（框架） | 2.10.0（01-15）<br/>2.11.0（03-20）<br/>2.12.0（05-11）<br/>2.13.0（07-03）<br/>2.14.0（08-26） | 64、52、53、54 | 约 8 周 |
| TE（领域库） | v2.13（02-28）<br/>v2.14（04-07）<br/>v2.15（05-04）<br/>v2.16（05-29）<br/>v2.17（07-06）<br/>v2.18（08-04） | 38、27、25、38、29 | 约 4.5 周 |
| FlashInfer（领域库） | 0.6.13（06-23）<br/>0.6.14（07-01）<br/>0.6.15（07-16）<br/>0.6.16（07-31）<br/>0.6.17（08-10）<br/>0.6.18（08-28） | 8、15、15、10、18 | 约 2 周 |
| vLLM（引擎） | v0.24.0（06-28）<br/>v0.25.0（07-11）<br/>v0.26.0（07-26）<br/>v0.27.0（08-10）<br/>v0.28.0（08-24） | 13、15、15、14 | 约 2 周 |
| SGLang（引擎） | v0.5.15（07-10）<br/>v0.5.16（07-24）<br/>v0.5.17（08-07）<br/>v0.5.18（08-20）<br/>v0.5.19（09-03） | 14、14、13、14 | 约 2 周 |

Table: 各层代表库的发版间隔（tag 所指提交的日期，2026 年除特别注明）

**说明**：

1. **越往下越慢**：厂商库约 16 周一个小版本，框架约 8 周，领域库 2 到 5 周，引擎 2 周；
2. **领域库内部差别很大**：TE 跟训练框架的节奏，一个月一版；FlashInfer 跟推理引擎的节奏，两周一版，还在 0.6.16 与 0.6.17 之间连发了三个 `.post` 补丁（08-02、08-04、08-07）；
3. 两个推理引擎几乎同步：都是两周一版。

### 2. 下层的版本经上层钉版本才到达引擎

一个库的新版本发出来，不等于上层的用户能用上。它要沿着依赖，被上一层写进自己的版本约束、再随上一层发版：

![2026 年 6 月到 9 月各库的发版时间线与钉版本关系](/img/in-post/operator-library-layering-and-ownership-release-timeline.svg)

**说明**：

- 圆点是版本线上的 tag，小竖线是补丁或 `.post` 版本；带圈的是被上层钉住的那一版，红字写明被谁钉，钉的版本在图左边界之外的用「←」标出；
- vLLM v0.28.0（08-24）钉 `flashinfer-python==0.6.16.post3`（08-07），中间隔 17 天；当时更新的 0.6.17（08-10）已经发布两周，没有被采用。SGLang v0.5.19（09-03）钉 0.6.18（08-28），只隔 6 天；
- vLLM v0.28.0 与 SGLang v0.5.19 都钉 `torch==2.13.0`（07-03）。PyTorch 2.14.0 在 vLLM v0.28.0 之后两天发布；SGLang v0.5.19 发布时 2.14.0 已经出来 8 天，仍然钉 2.13.0；
- NCCL 走得最远：PyTorch 2.13.0 的 CUDA 13.0 wheel 钉 `nvidia-nccl-cu13==2.29.7`，这一版的 tag 在 2026-02-27，在图的左边界之外；下一版 PyTorch 2.14.0 才换成 06-04 的 2.30.7。TE 一行也一样：Megatron-LM core_v0.18.0 的开发环境钉的是 05-29 的 v2.16。

把 NCCL 这条链算出来：

| 环节 | 版本 | 日期 | 与上一环的间隔 |
|---|---|---|---:|
| NCCL 发版 | 2.29.7 | 2026-02-27 | — |
| PyTorch 钉住它 | 2.13.0 的 CUDA 13.0 wheel | 2026-07-03 | 126 天 |
| vLLM 钉住这个 PyTorch | v0.28.0 | 2026-08-24 | 52 天 |

Table: NCCL 2.29.7 到达 vLLM v0.28.0 的路径

vLLM v0.28.0 发布那天，它默认装上的 NCCL 已经发布 178 天；这期间 NCCL 又发了 2.30.3、2.30.4、2.30.7、2.31.2 四个版本。**下层的新版本到达引擎的延迟，是沿途每一层钉版本延迟的和**。

### 3. 节奏差决定改动要等多久

把发版节奏和钉版本的延迟放在一起，就能估算一个改动落在哪一层、要等多久才能到用户手里：

| 改动落在 | 用户拿到它要经过 | 粗略的等待 |
|---|---|---|
| 引擎专属（vLLM `csrc`） | vLLM 下一个版本 | 2 周以内 |
| 独立领域库（FlashInfer） | FlashInfer 发版，vLLM 改钉版本，vLLM 发版 | 2 到 6 周（本例 0.6.16.post3 到 vLLM 用了 17 天） |
| 框架与编译器（PyTorch） | PyTorch 发版，vLLM 改 `torch==`，vLLM 发版 | 2 到 4 个月（PyTorch 8 周一版，vLLM 还要追上） |
| 硬件厂商库（NCCL） | NCCL 发版，PyTorch 改 wheel 依赖，PyTorch 发版，vLLM 改 `torch==` | 本例 178 天 |

Table: 一个改动落在不同层时，到达 vLLM 用户的路径与等待

这张表就是《算子的放置判据》里「发版与交付节奏」这条判据的来源：一个要随新模型每两周改一次的算子，放进 16 周一版、再经两次钉版本才到引擎的厂商库，模型一改就要等几个月。

引擎也留了绕过这条长链的口子：vLLM 的 `find_nccl_library` 先看环境变量 `VLLM_NCCL_SO_PATH`，设了就加载指定的 `libnccl.so`，不用 `torch` 带来的那个。代价是这时 vLLM 自己的 pynccl 和 PyTorch 的 `torch.distributed` 可能用着两个不同版本的 NCCL，兼容性由部署者负责。

### 4. 小结

- 发版间隔越往下越长：厂商约 16 周、框架约 8 周、领域库 2 到 5 周、引擎 2 周；
- 下层版本到达引擎的延迟是沿途钉版本延迟之和：vLLM v0.28.0 默认的 NCCL 已经发布 178 天；
- 改动落在哪一层，决定它多久能到用户手里。

## 五、层间的契约签成什么形式

> **FlashInfer 的 all-reduce 后端需要 NCCL ≥ 2.30.7，它为什么不把这个下限写进安装依赖？[^q4]**

### 1. 四种契约形式

层与层之间的契约，在源码里落成四种形式：

| 契约形式 | 写在哪里 | 什么时候检查 | 例子 |
|---|---|---|---|
| 精确的 wheel 版本（`==`） | `requirements`、`pyproject.toml`、wheel 元数据 | 安装时，由 pip 解析 | PyTorch 钉 `nvidia-nccl-cu13==2.29.7`<br/>vLLM 钉 `torch==2.13.0`、`flashinfer-python==0.6.16.post3`<br/>TE 元包钉 `transformer_engine_torch==2.18.0` |
| 版本范围加运行时探测 | 依赖里只写下限或不写；代码里查已安装的版本 | 安装时只查范围，其余到运行时 | Megatron-LM 的 `te` 可选依赖不写版本，代码里 120 处 `is_te_min_version`<br/>FlashInfer 的 `torch` 不写版本，NCCL 下限在运行时检查 |
| C ABI | C 头文件里的函数签名 | 加载 `.so`、查找符号时 | vLLM 的 pynccl 用 ctypes 声明 18 个 NCCL 函数<br/>TE 的 `nvte_*` 函数<br/>FlashInfer 的 TVM FFI 导出 |
| 算子 schema 与 Python API | schema 字符串；Python 函数签名 | schema 在注册时；Python API 在调用时 | `_C_cache_ops::reshape_and_cache_flash` 的 schema<br/>`flashinfer.sampling.top_k_top_p_sampling_from_logits` |

Table: 层间契约的四种形式

下面按层间的边界逐个看。

### 2. 厂商库与框架：精确的 wheel 版本

PyTorch 的每个 CUDA wheel 都把厂商库钉死到补丁号，写在 `.github/scripts/generate_binary_build_matrix.py`：

```python title=".github/scripts/generate_binary_build_matrix.py：CUDA 13.0 wheel 的厂商库依赖（PyTorch v2.13.0，节选）"
PYTORCH_EXTRA_INSTALL_REQUIREMENTS = {
    "13.0": (
        "cuda-toolkit[nvrtc,cudart,cupti,cufft,curand,cusolver,"
        "cusparse,cublas,cufile,nvjitlink,nvtx]==13.0.3; ... | "
        "nvidia-cudnn-cu13==9.20.0.48; platform_system == 'Linux' | "
        "nvidia-nccl-cu13==2.29.7; platform_system == 'Linux' | "
        ...
    ),
}
```

源文件里每个依赖是一整行字符串，这里把 `cuda-toolkit` 那一行折成两段；省略号处是 cuSPARSELt、NVSHMEM 等其余依赖和平台条件。

**说明**：

- cuBLAS 不单独出现，它是 `cuda-toolkit` 的一个 extra（`cublas`），版本跟着 CUDA 工具包走（13.0.3）；
- 同一个文件末尾在导入时执行 `validate_nccl_dep_consistency`：NCCL 的 wheel 版本必须和构建时用的 NCCL 源码 tag 一致，不一致就抛 `RuntimeError`。**框架用 `==` 把厂商库钉死，并在自己的 CI 里检查钉的版本和编译时用的版本是同一个**。

钉死的代价落在领域库身上。FlashInfer v0.6.18 的 `requirements.txt` 里有一段注释，讲它为什么不敢写 NCCL 的下限：

```text title="requirements.txt：FlashInfer 为什么不把 NCCL 写进基础依赖（v0.6.18，节选）"
# nvidia-nccl-cu13 is deliberately NOT a base dep: torch's cu13 wheels pin it
# EXACTLY (e.g. ==2.29.7), so any floor here (>=2.30.7 for B200 EP) makes the
# resolver evict torch — on aarch64 it backtracks all the way to the CPU-only
# torch 2.10.0 wheel. torch supplies libnccl; the >=2.30.7 B200 floor is
# enforced at runtime in flashinfer/moe_ep/core/validation/common.py
```

**说明**：

- `torch` 已经把 NCCL 钉成 `==2.29.7`，FlashInfer 再要求 `>=2.30.7`，两个约束无解，pip 只好去找别的 `torch` 版本，最后可能退到一个只有 CPU 的旧版本；
- 所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限检查挪到运行时，只在真正用到那个 all-reduce 后端时才报错。**厂商库的版本由框架这一层拥有，领域库只能在运行时探测**；
- 这也是第四章 NCCL 那条长链的根源：在一个装了 `torch` 的环境里，厂商库的版本只有一个来源。

### 3. 引擎直接签 C ABI：pynccl

vLLM 没有只通过 `torch.distributed` 用 NCCL，它用 ctypes 直接加载 `libnccl.so.2`，按 `nccl.h` 的声明逐个绑定函数：

```python title="vllm/distributed/device_communicators/pynccl_wrapper.py：用 ctypes 声明 ncclAllReduce（v0.28.0，节选）"
class NCCLLibrary:
    exported_functions = [
        # !ref ver +1
        Function("ncclGetVersion", ncclResult_t, [ctypes.POINTER(ctypes.c_int)]),
        # ncclResult_t  ncclAllReduce(
        #   const void* sendbuff, void* recvbuff, size_t count,
        #   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
        #   cudaStream_t stream);
        # !ref ar +12
        Function(
            "ncclAllReduce",
            ncclResult_t,
            [
                buffer_type,
                buffer_type,
                ctypes.c_size_t,
                ncclDataType_t,
                ncclRedOp_t,
                ncclComm_t,
                cudaStream_t,
            ],
        ),
        ...
    ]
```

**说明**：

- [每个函数](#ar)的参数类型照抄 C 头文件里的注释，这就是契约本身：NCCL 承诺 `ncclAllReduce` 的符号名和参数布局在 2.x 内不变；
- 契约在加载 `.so` 时被检查：符号找不到，ctypes 当场报错；参数布局变了，ctypes 检查不出来，只会在调用时算错或崩溃。所以 pynccl 初始化时先调 [`ncclGetVersion`](#ver) 取实际加载的版本；
- 这个文件一共声明了 18 个函数。**跳过两层直接签 C ABI，这 18 个签名就由 vLLM 自己维护**：NCCL 哪天改了某个函数的参数布局，PyTorch 的 `torch.distributed` 会随 PyTorch 发版一起改好，vLLM 的 ctypes 声明却要自己发现、自己改。

### 4. 领域库与上层：Python API 加版本约束

vLLM 用 FlashInfer 采样，契约就是一个 Python 函数签名加一个 `==` 版本：

```python title="vllm/v1/sample/ops/topk_topp_sampler.py：flashinfer_sample（v0.28.0，节选）"
def flashinfer_sample(logits, k, p, generators={}):
    """Sample from the logits using FlashInfer.

    NOTE: The outputs of this function do not necessarily match the outputs of
    the `random_sample` function. It only guarantees that the outputs are
    statistically equivalent.
    """
    import flashinfer

    ...
    # !ref call +3
    next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
        logits, k, p, deterministic=True
    )
    return next_token_ids.view(-1)
```

节选省略了只有 top-k 或只有 top-p 的两个分支。

**说明**：

- [调用](#call)依赖三件事：函数名、前三个参数的位置、`deterministic` 这个关键字。FlashInfer v0.6.18 里这个函数有 10 个参数，vLLM 只用其中 4 个；FlashInfer 改了其中任何一个，vLLM 要到第一次采样时才发现；
- 文档字符串写明了数值上的约定：输出和参考实现 `random_sample` 只在统计上等价，不逐位相同。**领域库给上层的数值承诺，要写在调用处**；数值契约怎样分级，是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的内容。

Megatron-LM 和 TE 之间是另一种做法：Python 类继承加运行时版本探测。`megatron/core/extensions/transformer_engine.py` 里的 `TELayerNormColumnParallelLinear` 直接继承 `te.pytorch.LayerNormLinear`，`TEDotProductAttention` 继承 `te.pytorch.DotProductAttention`；`pyproject.toml` 的 `te` 可选依赖只写 `transformer-engine[pytorch,core_cu13]`，不写版本。兼容性靠代码里的探测：

```python title="megatron/core/transformer/transformer_config.py：按 TE 版本开关功能（core_v0.18.0，节选）"
if not is_te_min_version("2.14.0"):
    ...
```

`megatron/core` 里这样的探测一共 120 处，要求的最低版本从 0.8.0 一直到 2.14.0。**一个宽松的版本约束，要用代码里分散的版本分支来补**：Megatron-LM 能同时跑在很多个 TE 版本上，代价是每个分支都要有人测试。Megatron-LM 自己的开发环境（`[tool.uv.sources]`）把 TE 钉在 git 提交 `4220403`，正是 TE v2.16 的 tag。

### 5. 框架与引擎：精确版本加 stable ABI 审计

vLLM v0.28.0 在三个地方写了同一个 PyTorch 版本：

| 位置 | 写法 | 作用 |
|---|---|---|
| `requirements/cuda.txt` | `torch==2.13.0` | 安装时：pip 装这个版本 |
| `pyproject.toml` 的 `[build-system]` | `"torch == 2.13.0"` | 构建时：在这个版本上编译扩展 |
| `CMakeLists.txt` | `set(TORCH_SUPPORTED_VERSION_CUDA "2.13.0")` | 构建时：版本不等就打 `WARNING`（夜间版除外） |

Table: vLLM v0.28.0 写 PyTorch 版本的三个地方

精确钉版本之外，vLLM 还在 CI 里审计二进制用了哪种 ABI。[《一个算子的构成》](/anatomy-of-an-operator.html)讲过，CUDA 算子已经迁到只用 stable ABI 的 `_C_stable_libtorch`；`.buildkite/check-torch-abi.py` 检查 wheel 里每个 `.so`，用了不稳定的 libtorch 接口、又不在白名单上的，CI 失败：

```python title=".buildkite/check-torch-abi.py：还没迁到 stable ABI 的白名单（v0.28.0）"
# Temporary allowlist of extensions not yet on the stable ABI.
# Shrink and remove over time.
ALLOWED_UNSTABLE_LIBRARIES: tuple[str, ...] = (
    # ROCm-only legacy extensions. Most ROCm ops have moved to
    # _C_stable_libtorch, but these two modules still bind libtorch directly.
    "_C.abi3.so",
    "_rocm_C.abi3.so",
    "third_party/deep_gemm/_C*.so",
)
```

**说明**：

- 白名单只剩三项：两个 ROCm 的旧扩展，和 vLLM 按上游提交构建进自己 wheel 的 DeepGEMM。**领域库的代码由上层交付时，它的 ABI 问题也一起交给了上层**；
- 脚本还会检查白名单里有没有「已经不再需要」的条目，迁移完就必须删，白名单只能缩小；
- stable ABI 让扩展不必随 PyTorch 版本重编，但 vLLM 仍然钉 `torch==2.13.0`：Python 层对 `torch` 的依赖（编译 pass、`torch.library`、Inductor 的行为）没有 ABI 那样的稳定承诺。

### 6. 契约在什么时候被检查

把四种契约按被检查的时刻排开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：层间契约在部署生命周期里被检查的时刻
flowchart TB
    I["<b>安装时：pip 解析依赖</b><br/>• 检查 == 与范围约束<br/>• 例：PyTorch 2.13.0 的 wheel 钉 nvidia-nccl-cu13==2.29.7"]
    B["<b>构建时：编译扩展、跑 CI</b><br/>• 构建用的 torch 版本<br/>• stable ABI 审计<br/>• 例：vLLM 的 check-torch-abi.py"]
    L["<b>加载时：import 与 dlopen</b><br/>• C ABI 的符号<br/>• 算子 schema 注册<br/>• 例：pynccl 找不到符号当场报错"]
    R["<b>调用时：第一次走到那行代码</b><br/>• Python API 的签名<br/>• 运行时版本探测<br/>• 例：is_te_min_version、FlashInfer 的 NCCL 下限检查"]
    N["<b>运行中：结果才看得出来</b><br/>• C ABI 的参数布局变了<br/>• 数值语义变了<br/>• 例：只能靠容忍度测试和回归基准发现"]
    I -- "装上了" --> B
    B -- "编出来了" --> L
    L -- "加载成功" --> R
    R -- "调用不报错" --> N
```

**说明**：

- 越往下，发现问题越晚、代价越大。精确的 `==` 把不兼容挡在安装时；宽松的范围把检查推到调用时，甚至推到只能看结果；
- **契约越松，越需要测试来补**。Megatron-LM 选宽松，靠的是 120 处版本分支各自有测试；vLLM 选精确，换来的是第四章那条长链。

### 7. 小结

- 层间契约有四种：精确 wheel 版本、版本范围加运行时探测、C ABI、算子 schema 与 Python API；
- 厂商库的版本由框架用 `==` 拥有，领域库只能在运行时探测；
- 契约检查得越早越便宜；放松了的契约要用测试补上。

## 六、组织边界：正确性与性能的承诺签在哪一层

> **一个新模型带来的新算子，第一个实现为什么应该是 PyTorch 原生写法？[^q5]**

### 1. 四类团队与三条边界

算子相关的团队大致有四类：写模型的算法团队，维护框架或引擎的团队，写 kernel 的团队（可能在引擎内部，也可能是 FlashInfer、TE 这样的独立库），硬件厂商。它们之间有三条边界，每条边界交付的东西不同：

| 边界 | 交付物 | 谁验收 | 源码里的例子 |
|---|---|---|---|
| 算法团队 → 框架 / 引擎团队 | 用 PyTorch 原语写成、能跑通的模型代码；它就是数值上的定义 | 框架 / 引擎团队 | vLLM IR 算子的 `native` 实现<br/>SGLang `BaseFusedOp` 必须有的 `forward_native` |
| 框架 / 引擎团队 ↔ kernel 团队 | 算子 schema、参考实现、按数据类型的容忍度、固定形状集合上的性能基准 | 框架 / 引擎的测试与回归体系，自动执行 | `vllm/ir/tolerances.py` 与 `tests/kernels/ir/`<br/>`benchmarks/kernels/benchmark_rmsnorm.py` |
| 框架 ↔ 硬件厂商 | C ABI、wheel 版本、覆盖矩阵（哪些算子在哪些数据类型上可用） | 框架的 CI | PyTorch 钉 `nvidia-*` 并校验 NCCL 源码 tag |

Table: 三条组织边界与各自的交付物

**正确性与性能的承诺都签在契约这一层**：schema、参考实现、容忍度、基准形状都属于算子的契约（[《一个算子的构成》](/anatomy-of-an-operator.html)），由框架一方持有；kernel 团队交付的实现要在这份契约上自动验收，而不是在某个 kernel 的实现细节里约定。

### 2. 正确性基准：先用 PyTorch 原生实现跑通

一个新算子的第一个实现应该是 PyTorch 原语的组合，因为它一个实现同时扮演四个角色：

1. **语义定义**：之后任何 kernel「对不对」，都拿它的输出比；
2. **回退**：任何平台、任何参数都能跑，选择表的表尾永远有它；
3. **Fake 实现**：原语在 Fake 张量上能跑，编译时不断图；
4. **编译器的输入**：开编译时 Inductor 能把它和前后的算子融合。

SGLang v0.5.19 把这一条写成了硬性要求。`python/sglang/kernels/README.md` 描述它的统一算子契约 `BaseFusedOp`：每个实现来源一个 `forward_<backend>` 方法（`forward_triton`、`forward_jit`、`forward_aot`、`forward_flashinfer`、`forward_deepgemm`、`forward_aiter` 等），其中 `forward_native` 标为 **required**，是「其他所有实现都要与之比对的纯 torch 正确性参考」。

有了原生实现，算子才按收益逐层下沉：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新算子从原生实现开始，按收益逐层下沉
flowchart TB
    N["<b>PyTorch 原生实现：模型代码里的原语组合</b><br/>• 语义定义<br/>• 回退<br/>• Fake 实现<br/>• 编译器的输入"]
    C["<b>框架与编译器</b><br/>• 开编译时 Inductor 把它和前后算子融成一个 kernel"]
    E["<b>引擎专属 kernel</b><br/>• 写进 csrc 并注册成 provider，随引擎两周一版发布"]
    D["<b>独立领域库</b><br/>• 进入 FlashInfer、TE 一类库，被多个框架和引擎共用"]
    V["<b>硬件厂商库</b><br/>• 语义标准、多年不变的原语，如 GEMM 与集合通信"]
    classDef eng fill:#fde7e9,stroke:#c62828
    classDef fw fill:#e3f2fd,stroke:#1565c0
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef ven fill:#eceff1,stroke:#546e7a
    class C fw
    class E eng
    class D dom
    class V ven
    N -- "开编译就有" --> C
    C -- "编译器生成的不够快" --> E
    E -- "别的引擎也要、接口稳定了" --> D
    D -- "成为行业标准原语" --> V
```

**说明**：

- 每往下一步，作用范围变大、发版变慢、改动变贵；所以只在上一层确实不够时才往下走；
- 每条边上的条件只是提示，完整的判据（与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属）在[《算子的放置判据》](/operator-placement-criteria.html)；每一步要过哪些关口，在[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)；
- 下沉之后原生实现不删：它继续当语义定义和回退。

### 3. 性能承诺：写在契约层，用固定基准验收

vLLM v0.28.0 的 `benchmarks/kernels/` 下有 66 个文件，`benchmark_rmsnorm.py` 是一个很好的样本，它同时比了三层的实现：

| provider | 实现 | 所在的层 |
|---|---|---|
| `huggingface` | `HuggingFaceRMSNorm`：PyTorch 原语写的参考实现 | 框架与编译器（不编译时逐个调 ATen） |
| `flashinfer` | `flashinfer.norm.rmsnorm` / `fused_add_rmsnorm` | 独立领域库 |
| `vllm` | `vllm._custom_ops` 里的 `rms_norm` / `fused_add_rms_norm` | 引擎专属 |

Table: benchmark_rmsnorm.py 比较的三个实现（vLLM v0.28.0）

它的形状集合是 `head_num` ∈ {32, 48}（隐藏维度 = `head_num` × 128，即 4096 和 6144）、batch ∈ {1, 4, 16, 64}、序列长度 ∈ {64, 128, 256, 512, 1024}，共 2 × 4 × 5 = 40 组，数据类型 bf16，用 `triton.testing.do_bench` 取中位数；`calculate_diff` 用 atol、rtol 都是 1e-2 检查三者输出一致。

这份脚本有一份性能承诺需要的大部分内容，但它不是承诺：`.buildkite` 和 `.github` 下没有任何地方引用 `benchmarks/kernels/`，它要靠人手动跑，结果也没有阈值。把它变成一份可以验收的承诺，要补上几项：

| 项 | 内容 | 这份脚本里有没有 |
|---|---|---|
| 硬件 | 指定型号（H100 SXM）与驱动、CUDA 版本 | 没有，跑在哪块卡上算哪块 |
| 形状集合 | 来自真实模型的形状，含 decode 的小 batch | 有：40 组 |
| 数据类型 | bf16、fp16，必要时 fp8 | 只有 bf16 |
| 正确性 | 与参考实现比，用契约里按数据类型的容忍度 | 有比对，但阈值写死成 1e-2，不是 `tolerances.py` 里 bf16 的 atol 1e-3、rtol 1.6e-2 |
| 性能基线与阈值 | 相对参考实现或上一版本的比例，退化超过阈值即失败 | 没有，只出图 |
| 执行方式 | 进入 CI 或定期的回归任务，结果有人签字 | 没有，手动运行 |

Table: 一份可以验收的性能承诺与 benchmark_rmsnorm.py 的差距

**说明**：

- 承诺写在契约层，是因为只有契约层的东西（参考实现、容忍度、形状集合）对所有实现都相同：换一个 provider，甚至换一个库，同一份承诺照样能验；
- 写在 kernel 实现里的承诺（launch 函数里「这个形状走这条分支」）没法对比、没法自动验收，也不随实现替换而保留；
- 基准怎样进入回归体系、退化怎样归因到具体实现，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

> [!NOTE] Java 经验参照：JDK、公共库、应用框架与业务代码
>
> Java 后端工程师熟悉一个相似的分层：JDK 在最下面，Guava、Netty、Apache Commons 一类公共库在上面，Spring 一类应用框架再上面，最上面是业务代码。对得上的是两条：越往下越稳定、发版越慢、越多人依赖（JDK 半年一个版本，业务代码天天发）；依赖只能向下，公共库不能引用 Spring 的类，就像 FlashInfer 的 kernel 核心不包含 PyTorch 的头文件。
>
> 对不上的也有两条。第一，JDK 是开源的，出了问题可以读源码、打补丁；算子的最下层 cuBLAS、cuDNN 是闭源二进制，只能等厂商发版。第二，Maven 遇到两个模块要同一个库的不同版本时，可以按就近原则仲裁，实在不行用 shading 改包名各带一份；Python 的原生扩展只有把源码编进自己的 wheel 才能这样做（vLLM 对 FlashAttention 就是如此），直接从 pip 装的依赖做不到，一个环境里只能有一个 `flashinfer-python`、一个 `nvidia-nccl-cu13`，vLLM v0.28.0 和 SGLang v0.5.19 钉的 FlashInfer 不同，就装不进同一个环境。

### 4. 小结

- 三条组织边界交付的分别是：原生模型代码、算子契约加基准、C ABI 加 wheel 版本；
- 正确性和性能的承诺都签在契约层，由框架一方持有，用自动执行的测试与基准验收；
- 新算子从 PyTorch 原生实现开始，按收益逐层下沉，原生实现留下当语义定义和回退。

## 七、本文小结

1. **四层按作用范围划分**：硬件厂商库（一种硬件上的全部软件）、独立领域库（多个框架与引擎）、框架与编译器（一个框架上的全部模型）、引擎专属（一个引擎）。分层看维护者、发版单位与作用范围，不看技术栈。
2. **依赖只指向作用范围更大的层**：FlashInfer 的 kernel 核心通过 TVM FFI 导出、不包含任何 PyTorch 头文件，TE 的核心是 `extern "C"` 的 `nvte_*` 函数，框架只出现在薄薄的 Python 绑定里。
3. **工具链与分层正交**：每层都用 CUTLASS，版本从 2025-09 的提交到 v4.6.1 各不相同；编译期消费的工具链可以各钉各的，Triton、CuTe DSL 这类运行期消费的工具链一个环境只能有一个版本。谁维护定义决定层，谁生成代码只是工具链。
4. **归属要按调用点和配置说**：H100、TP=2、默认 `-O2` 时，RMSNorm 和前面的 all-reduce 一起被换成 FlashInfer 的融合 kernel；TP=1 时由 Inductor 生成；`--enforce-eager` 时是 vLLM 自己的 kernel。
5. **发版越往下越慢**：NCCL 约 16 周、PyTorch 约 8 周、TE 约 4.5 周、FlashInfer 与两个引擎约 2 周。下层版本到引擎的延迟是沿途钉版本延迟之和，vLLM v0.28.0 默认的 NCCL 2.29.7 已发布 178 天。
6. **层间契约有四种形式**：精确的 wheel 版本、版本范围加运行时探测、C ABI、算子 schema 与 Python API。厂商库版本由框架用 `==` 拥有，领域库只能在运行时探测；契约越松越要靠测试补。
7. **承诺签在契约层**：正确性基准是 PyTorch 原生实现，性能承诺是契约层上固定硬件、固定形状、带阈值、自动执行的基准；vLLM 的 `benchmark_rmsnorm.py` 有形状集合和三层实现的对比，但没有阈值、不进 CI，还不是承诺。

## 八、自测

1. vLLM v0.28.0、两块 H100、TP=2、默认配置下做 decode，`post_attention_layernorm` 这次 RMSNorm 实际由哪一层的代码执行？改成 `--enforce-eager` 呢？

   <details markdown="1"><summary>答案</summary>
   默认配置下由独立领域库执行：`-O2` 打开了 `AllReduceFusionPass`（TP > 1、H100、装了 FlashInfer），它把 o_proj 之后的 all-reduce 和这次加残差的 RMSNorm 一起换成 FlashInfer 的 `allreduce_fusion`。`--enforce-eager` 时不编译，这个 pass 不存在，all-reduce 走 vLLM 的 custom all-reduce，RMSNorm 由 `vllm_c` provider 调 `torch.ops._C.fused_add_rms_norm`，都在引擎专属层。
   </details>

2. 同样的模型改用 TP=8，batch 128 的 decode 步里，all-reduce 后面那次 RMSNorm 由谁执行？为什么和 batch 64 不同？

   <details markdown="1"><summary>答案</summary>
   由 Inductor 生成的 Triton kernel 执行（框架与编译器层），all-reduce 由 vLLM 的通信层另外按大小选实现。H100 上 TP=8 的融合上限是 0.5 MiB，每个 token 的隐藏状态 4096 × 2 字节 = 8 KiB，上限折合 64 个 token；batch 128 超过上限，落在另一个编译区间，那个区间的图不做融合替换。batch 64 正好等于上限，仍然融合。
   </details>

3. vLLM v0.28.0 默认装上的 NCCL 是哪个版本？它经过了哪几次钉版本？

   <details markdown="1"><summary>答案</summary>
   2.29.7（tag 在 2026-02-27）。PyTorch 2.13.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.29.7` 钉住它（07-03，相隔 126 天）；vLLM v0.28.0 用 `torch==2.13.0` 钉住这个 PyTorch（08-24，再隔 52 天）。vLLM 发版时这个 NCCL 已经发布 178 天。
   </details>

4. FlashInfer 的一个通信后端要求 NCCL ≥ 2.30.7，为什么它不在 `requirements.txt` 里写 `nvidia-nccl-cu13>=2.30.7`？

   <details markdown="1"><summary>答案</summary>
   因为 `torch` 的 CUDA 13 wheel 把 NCCL 钉成精确版本（如 `==2.29.7`），再加一个 `>=2.30.7` 的下限会让依赖无解，pip 会去换 `torch` 的版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限放到运行时检查。
   </details>

5. 一个 vLLM 进程里，vLLM 的扩展按 CUTLASS v4.4.2 编译，FlashInfer 按 CUTLASS 的另一个提交编译，会冲突吗？两者若要求不同版本的 `nvidia-cutlass-dsl` 呢？

   <details markdown="1"><summary>答案</summary>
   CUTLASS 不冲突：它是只有头文件的模板库，在各自的编译单元里展开、编进各自的 `.so`，运行时没有一个需要加载的「CUTLASS 库」。`nvidia-cutlass-dsl` 会冲突：它是运行时生成 kernel 的 Python 包，一个环境只能装一个版本，所以 vLLM v0.28.0 与 SGLang v0.5.19 都钉 4.6.2。
   </details>

6. Megatron-LM 的 `swiglu` 最终跑的是 Inductor 生成的 Triton kernel，它属于框架与编译器层吗？

   <details markdown="1"><summary>答案</summary>
   不属于，它属于引擎专属层。函数定义在 `megatron/core/fusions/fused_bias_swiglu.py`，由 Megatron-LM 维护、随 Megatron-LM 发版；`@jit_fuser` 在 PyTorch ≥ 2.2 时等于 `torch.compile`，只决定代码由谁生成。层由谁维护定义决定，生成方式属于与分层正交的工具链。
   </details>

7. vLLM v0.28.0 的 `benchmark_rmsnorm.py` 比较了三层的 RMSNorm 实现、有 40 组形状和正确性比对。要让它成为 kernel 团队对框架团队的性能承诺，至少还缺哪三项？

   <details markdown="1"><summary>答案</summary>
   缺指定的硬件（型号、驱动、CUDA 版本）、性能基线与退化阈值（现在只出图）、自动执行（现在 `.buildkite` 与 `.github` 都不引用它，要手动跑）。另外它的正确性阈值写死成 1e-2，应改用契约里按数据类型的容忍度（bf16 为 atol 1e-3、rtol 1.6e-2）。
   </details>

[^q0]: 四层，按作用范围从大到小：硬件厂商库（cuBLAS、cuDNN、NCCL，NVIDIA 维护，NCCL 约 16 周一个小版本，二进制交付）；独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE，领域团队或社区维护，FlashInfer 约 2 周、TE 约 4.5 周一版，自己的 wheel 或被上层按 commit 编进二进制）；框架与编译器（PyTorch 的 ATen、SDPA、FlexAttention、Inductor，PyTorch 团队维护，约 8 周一版）；引擎专属（vLLM 的 `csrc`、SGLang 的 `sglang-kernel`、Megatron-LM 的 `fusions`，随引擎约 2 周一版）。写 kernel 的工具链（CUTLASS、Triton、CuTe DSL）与分层正交。依赖只指向作用范围更大的层。契约按边界签成不同形式：厂商库与框架之间是 C ABI 加精确的 wheel 版本（PyTorch 钉 `nvidia-nccl-cu13==2.29.7`）；领域库与上层之间是 Python API 加版本约束（vLLM 钉 `flashinfer-python==0.6.16.post3`，Megatron-LM 用 120 处 `is_te_min_version` 探测）；框架与引擎之间是精确的 `torch==` 加算子 schema 与 stable ABI 审计。正确性与性能的承诺签在算子契约这一层。详见[第二章](#二四层与正交的工具链)、[第四章](#四各层的维护者与发版节奏)、[第五章](#五层间的契约签成什么形式)。

[^q1]: 推理表（vLLM v0.28.0，H100，默认 `-O2`，TP=2）：投影的 cuBLAS、logits 汇集的 NCCL 属厂商库（NVIDIA）；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；嵌入的 ATen kernel、Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 与 all-reduce 都换成 vLLM 自己的 kernel；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、attention、激活、损失、优化器都在框架层，投影与通信在厂商层；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，`swiglu` 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。详见[第三章](#三逐算子归属一步-decode-与一步训练)。

[^q2]: 写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收。不写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.28.0 的 `benchmark_rmsnorm.py` 已有三层实现的对比和 40 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。详见[第六章](#六组织边界正确性与性能的承诺签在哪一层)。

[^q3]: NCCL 2.29.7，tag 在 2026-02-27。它经过两次钉版本才到 vLLM：PyTorch 2.13.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.29.7` 钉住它（2026-07-03，隔 126 天），vLLM v0.28.0 用 `torch==2.13.0` 钉住这个 PyTorch（2026-08-24，再隔 52 天），vLLM 发版时它已发布 178 天，其间 NCCL 又发了 2.30.3、2.30.4、2.30.7、2.31.2。想绕过这条链，可以用 `VLLM_NCCL_SO_PATH` 让 vLLM 的 pynccl 加载别的 `libnccl.so`，兼容性由部署者负责。详见[第四章](#四各层的维护者与发版节奏)。

[^q4]: 因为 `torch` 的 CUDA 13 wheel 已经把 NCCL 钉成精确版本（PyTorch 2.13.0 是 `==2.29.7`），FlashInfer 再写 `>=2.30.7` 会让依赖无解，pip 会改装别的 `torch` 版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer v0.6.18 让 `torch` 提供 `libnccl`，把下限检查放到运行时，只在用到那个后端时报错。在装了 `torch` 的环境里，厂商库的版本由框架这一层拥有，领域库只能在运行时探测。详见[第五章第 2 节](#2-厂商库与框架精确的-wheel-版本)。

[^q5]: 因为 PyTorch 原生实现一份代码同时承担四个角色：语义定义（之后任何 kernel 都拿它的输出比对）、回退（任何平台、任何参数都能跑）、Fake 实现（编译时不断图）、编译器的输入（开编译时 Inductor 能把它和前后算子融合）。SGLang v0.5.19 的 `BaseFusedOp` 把 `forward_native` 标为必须实现的正确性参考，vLLM 的 IR 算子把它注册为 `native` provider。之后按收益逐层下沉：编译器生成不够快才写引擎 kernel，别的引擎也要、接口稳定了才进领域库；下沉后原生实现不删。详见[第六章第 2 节](#2-正确性基准先用-pytorch-原生实现跑通)。
