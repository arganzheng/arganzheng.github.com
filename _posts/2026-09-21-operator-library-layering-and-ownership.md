---
layout: post
series: operator-engineering
title: "算子工程（04）：算子库的分层与归属"
subtitle: "Layering and Ownership of Operator Libraries: Vendor, Domain, Framework and Engine"
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, FlashInfer, Architecture, AI-Infra]
catalog: true
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期），版本号、发版日期与钉版本关系也取到这一天；对照的 SGLang 是同期的 v1.0.0，FlashInfer 是 v0.35.0 钉的 0.7.6.post1。

[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)把一步训练和一步推理的两张来源表逐行对齐，回答了训练和推理的算子在哪里共享、在哪里分叉。这一篇换一个角度看同样的两张表：每一格的算子由哪个库提供，那个库归谁维护、多久发一次版，上层又通过什么接口用它。

例子贯穿全篇：vLLM v0.35.0 在两块 H100 上以 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多块卡上，按行切分的线性层算完要做一次 all-reduce，把各卡的部分和加起来。")=2 服务 Llama 3 8B（bf16，其余全用默认配置），跑一步 decode。这一步里：

- 五个投影（QKV、O、gate_up、down、lm_head）经 `F.linear` 调 [cuBLAS](# "tip: CUDA Basic Linear Algebra Subroutines，NVIDIA 的稠密线性代数库，随 CUDA 工具包发布，闭源。cuBLASLt 是它的轻量接口，支持更多融合与数据类型。")；
- attention 来自 vLLM 组织维护的 FlashAttention 分支，KV 写入来自 vLLM 自己的 CUDA kernel；
- RoPE 和 SiluAndMul 由 PyTorch 的编译器 Inductor 现场生成 Triton kernel；
- 每次 all-reduce 连同它后面的加残差和 RMSNorm，被换成 FlashInfer 的一个融合 kernel；采样也交给 FlashInfer；
- logits 在两张卡之间做 all-gather，走 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库，提供 all-reduce、all-gather 等多卡通信原语，开源。")。

这些库分属四个维护方，发版间隔从一周多到三个多月不等。本文的核心问题是：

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
        C4["<b>维护者与发版节奏（第四章）</b><br/>• 用 tag 日期算发版间隔：从 14 周到 2 周<br/>• NCCL 经两次钉版本，到 vLLM v0.35.0 时已发布 186 天"]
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
| 二 | 四层与正交的工具链 | 按作用范围分层，定层的三个问题<br/>依赖只指向作用范围更大的层<br/>工具链是正交的一维 |
| 三 | 逐算子归属 | 一步 decode 的算子来源<br/>同一个 RMSNorm 落在三层，认错层的排查<br/>一步训练的两种分层 |
| 四 | 维护者与发版节奏 | 用 tag 日期算发版间隔<br/>下层的版本经上层钉版本才到达引擎<br/>节奏差决定改动要等多久，修复与止血放在哪层 |
| 五 | 层间的契约 | 四种契约形式<br/>厂商库与框架：精确的 wheel 版本<br/>引擎直接签 C ABI：pynccl<br/>领域库与上层：Python API 加版本约束<br/>框架与引擎：精确版本加 stable ABI 审计<br/>契约在什么时候被检查 |
| 六 | 组织边界 | 四类团队与三条边界<br/>正确性基准：先用 PyTorch 原生实现跑通；Gemma RMSNorm 的归属<br/>性能承诺：写在契约层，用固定基准验收 |
| 七 | 本文小结 |  |
| 八 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、四层与正交的工具链

### 1. 按作用范围分层

先把三个词说清楚：

- **发版单位**：用户一次安装拿到的那个包。Python 生态里是一个 [wheel](# "tip: Python 的二进制安装包，扩展名 .whl，本质是一个 zip：里面有 .py 文件、编好的 .so 文件，以及一个 METADATA 文件，用 Requires-Dist 行声明它依赖哪些包、什么版本。pip install 装的就是它。")：`pip install vllm==0.35.0` 拿到的 `vllm` wheel 里既有 Python 代码，也有编好的 CUDA 扩展 `.so`，它们一起发版、一起升级；
- **维护者**：有权改这份代码、决定什么时候发版的团队；
- **作用范围**：一个库里的算子服务多少使用方。cuBLAS 的矩阵乘服务所有在 NVIDIA GPU 上做线性代数的软件；vLLM 的 KV 写入 kernel 只服务 vLLM。

**钉版本**指在依赖声明里用 `==` 写死上游的版本号，例如 vLLM v0.35.0 的 `requirements/cuda.txt` 写 `torch==2.14.0`：pip 只会装这一个版本，上游发了新版也不会自动用上。

四层按作用范围从大到小排：

| 层 | 作用范围 | 代表库与版本 | 维护者 | 交付形式 |
|---|---|---|---|---|
| 硬件厂商库 | 一种硬件上的全部软件 | cuBLAS / cuBLASLt（CUDA 13.0.3 工具包）<br/>cuDNN 9.24.0.43<br/>NCCL 2.30.7 | 硬件厂商（这里是 NVIDIA） | 二进制；pip 上是 `nvidia-*`、`cuda-toolkit` 这类 wheel。cuBLAS、cuDNN 闭源，NCCL 开源 |
| 独立领域库 | 多个框架、多个引擎 | FlashInfer 0.7.6.post1<br/>FlashAttention（含 vLLM 的分支）<br/>DeepGEMM<br/>Transformer Engine（TE）v2.18 | 领域团队或社区：FlashInfer 团队、Dao-AILab、DeepSeek、NVIDIA 的 TE 团队 | 自己的 wheel（可带 JIT 编译），或被上层按 commit 拉源码编进自己的二进制 |
| 框架与编译器 | 一个框架上的全部模型 | PyTorch：ATen、SDPA、FlexAttention、Inductor | PyTorch 团队 | `torch` wheel；Inductor 生成的 kernel 在用户机器上现场编译 |
| 引擎专属 | 一个引擎 | vLLM 的 `csrc`（`_C`、`_C_cache_ops`、`_C_custom_ar`）<br/>SGLang 的 `sglang-kernel` 0.4.11<br/>Megatron-LM 的 `megatron/core/fusions/` | 各引擎的维护者 | 随引擎的 wheel 发布 |

Table: 算子库的四层（厂商库版本取 PyTorch 2.14.0 的 CUDA 13.0 wheel 所钉的版本）

表里厂商库的三个版本，是 vLLM v0.35.0 钉住的 PyTorch 2.14.0、按 CUDA 13.0 构建的 wheel 声明的依赖（SGLang v1.0.0 钉的是它的补丁版 2.14.1），第五章第 2 节会看到它们写在哪里。

![四层算子库与正交的工具链（vLLM v0.35.0、SGLang v1.0.0、Megatron-LM core_v0.18.0 一侧的真实版本）](/img/in-post/operator-library-layering-and-ownership-four-layers.svg)

**说明**：

- 四条横带是四层，越往下作用范围越大。每个方框是一个真实的库，写的是本系列锚点钉住的版本；
- 右侧竖栏是写 kernel 用的工具链，按横带对齐：**每一层都在用 CUTLASS，用的却不是同一个版本**，这一点在本章第 3 节展开；
- 引擎专属一层里，SGLang 的 `sglang-kernel` 放在 SGLang 仓库的 `python/sglang/kernels/aot` 目录下，却是一个单独发版的 wheel（版本 0.4.11，作者写的是「SGLang Kernel Team」）。它仍然只服务 SGLang，作用范围决定它属于引擎专属，而不是独立领域库。

**分层的依据是作用范围、维护者和发版单位，不是技术栈**。一个库用不用 CUTLASS、是不是开源、是 C++ 还是 Python，都不改变它在哪一层。

给一个算子定层，就是依次回答三个问题：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：给一次算子调用定层的三个问题
flowchart TB
    Q0["<b>一次具体的算子调用</b><br/>• 模型、硬件、并行度、编译选项都已确定"]
    Q1["<b>① 实际执行的代码在哪个 wheel 里</b><br/>• 这个 wheel 就是它的发版单位<br/>• 代码是上游的、却编进了别人的 wheel，按编进去的那个算"]
    Q2["<b>② 这个 wheel 由谁维护</b><br/>• 出了问题找谁、谁决定发版"]
    Q3{"③ 有几个使用方"}
    V["<b>硬件厂商库</b><br/>• 一种硬件上的全部软件"]
    D["<b>独立领域库</b><br/>• 多个框架、多个引擎"]
    F["<b>框架与编译器</b><br/>• 一个框架上的全部模型"]
    E["<b>引擎专属</b><br/>• 只有一个引擎"]
    Q0 --> Q1 --> Q2 --> Q3
    Q3 -- "整个硬件生态" --> V
    Q3 -- "几个框架和引擎" --> D
    Q3 -- "一个框架" --> F
    Q3 -- "一个引擎" --> E
    classDef eng fill:#fde7e9,stroke:#c62828
    classDef fw fill:#e3f2fd,stroke:#1565c0
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef ven fill:#eceff1,stroke:#546e7a
    class E eng
    class F fw
    class D dom
    class V ven
```

**说明**：

- 第 ① 问的对象是「这一次调用实际跑的代码」，不是算子的名字。同一个 RMSNorm 换一个配置，跑的代码就在另一个 wheel 里（第三章第 2 节）；
- 第 ① 问的第二条处理「代码属于甲、交付属于乙」的情况：PyTorch 编进 `torch` wheel 的 FlashAttention 按框架层算，但修 bug 要等上游（本章第 2 节）；
- 第 ② 问决定出了问题找谁，第 ③ 问决定改动有多贵：使用方越多，接口越不能随便改，发版越慢（第四章）。

拿本文例子里的五个算子各走一遍：

| 调用 | ① 实际代码所在的 wheel | ② 维护者 | ③ 使用方 | 层 |
|---|---|---|---|---|
| KV 写入 `reshape_and_cache_flash` | `vllm`（扩展模块 `_C_cache_ops`） | vLLM 维护者 | 只有 vLLM：它按 vLLM 的 `slot_mapping` 寻址 | 引擎专属 |
| 采样 `top_k_top_p_sampling_from_logits` | `flashinfer-python` | FlashInfer 团队 | vLLM、SGLang 等多个引擎 | 独立领域库 |
| 投影 `F.linear` 里的矩阵乘 | `cuda-toolkit` 的 `cublas` 部分 | NVIDIA | 所有用 CUDA 做线性代数的软件 | 硬件厂商库 |
| Megatron-LM 的 `swiglu` | `megatron-core` | Megatron-LM 维护者 | 只有 Megatron-LM | 引擎专属（代码由 Inductor 生成也不变，本章第 3 节） |
| SDPA 的 FlashAttention 后端 | `torch`（上游 FlashAttention 的源码按提交编进来） | 交付：PyTorch 团队；代码：上游 Dao-AILab | 一个框架上的全部模型 | 框架与编译器 |

Table: 五个算子调用按三个问题定层

第一行最值得细看，因为它说明了**为什么 KV 写入留在引擎里**。vLLM 把 KV cache 切成固定大小的块（v0.35.0 默认一块 64 个 token，`vllm/config/cache.py` 的 `DEFAULT_BLOCK_SIZE`），每个 token 在 cache 里的位置用一个整数 `slot` 表示：`slot = 块号 × block_size + 块内偏移`。`reshape_and_cache_flash` 一个线程块处理一个 token，先把 slot 拆回块号和偏移：

```cpp title="csrc/cache_kernels.cu：reshape_and_cache_flash_kernel 的寻址（v0.35.0，节选）"
const int64_t token_idx = blockIdx.x;
const int64_t slot_idx = slot_mapping[token_idx];
// NOTE: slot_idx can be -1 if the token is padded
if (slot_idx < 0) {
  return;
}
// !ref slot-split +1
const int64_t block_idx = slot_idx / block_size;
const int64_t block_offset = slot_idx % block_size;
```

**例子**（`block_size` 取 16，数小一些好算）：一个 token 的 slot 是 115，[拆开](#slot-split)得块号 115 / 16 = 7、块内偏移 115 % 16 = 3，于是写进第 7 块的第 3 行；slot 为 −1 的是 CUDA Graph 补齐出来的假 token，直接跳过。

FlashInfer 也有写分页 KV cache 的函数 `flashinfer.page.append_paged_kv_cache`，但它要的元数据完全不同：`batch_indices`、`positions`、`kv_indices`、`kv_indptr`、`kv_last_page_len` 五个张量，描述的是 FlashInfer 自己的分页格式。**一个算子的接口由谁的私有数据结构决定，它就归谁**：`slot_mapping` 是 vLLM 调度器每一步算出来的，格式随 vLLM 的 KV 管理一起变，这个 kernel 只能跟着 vLLM 两周一版地改。假如把它挪进 FlashInfer，vLLM 每改一次 KV 布局，都要先等 FlashInfer 发版、再改钉版本（第四章第 3 节算过，要 1 到 5 周）。

### 2. 依赖只指向作用范围更大的层

「A 依赖 B」在这里有两种具体形式：A 的 wheel 元数据里写了 B（pip 安装 A 时会装 B），或者 A 的代码在 import / 加载时用到 B 的函数、头文件、`.so`。两种都意味着 B 改了接口，A 可能要跟着改。

四层之间的依赖有一个方向：**作用范围小的依赖作用范围大的，反过来不行**。厂商库不知道 PyTorch 的存在；框架不依赖任何引擎；引擎可以越过中间两层直接用厂商库（第五章第 3 节的 pynccl 就是这样）。

领域库与框架之间看起来有双向的依赖：FlashInfer 的 `requirements.txt` 列了 `torch`，它的 Python 函数接受 `torch.Tensor`；PyTorch 反过来把上游 FlashAttention 作为 `third_party/flash-attention` 子模块，在 `aten/src/ATen/CMakeLists.txt` 里把它的 `.cu` 文件编进 ATen。仔细看两边的方式，方向其实是一致的：

```cpp title="csrc/flashinfer_norm_binding.cu：FlashInfer 导出 RMSNorm 的方式（v0.7.6.post1，节选）"
#include "tvm_ffi_utils.h"

void rmsnorm(TensorView out, TensorView input, TensorView weight,
             double eps, bool enable_pdl);
void fused_add_rmsnorm(TensorView input, TensorView residual,
                       TensorView weight, double eps, bool enable_pdl);

// !ref tvm-export +1
TVM_FFI_DLL_EXPORT_TYPED_FUNC(rmsnorm, rmsnorm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_add_rmsnorm, fused_add_rmsnorm);
```

节选只留了 RMSNorm 的两个函数（源文件里还有 LayerNorm、Gemma RMSNorm 等九个），两个声明按排版重新折了行。

**说明**：

- FlashInfer 的 C++ / CUDA 代码通过 [TVM FFI](# "tip: Apache TVM 项目拆出来的一套跨语言调用接口（apache-tvm-ffi 包）：用 C 风格的函数签名和 DLPack 张量视图在 C++ 与 Python 之间传递张量，不依赖任何深度学习框架的 C++ 类型。") [导出函数](#tvm-export)，参数是 `TensorView`，不是 PyTorch 的 `at::Tensor`。0.7.6.post1 的 `csrc` 与 `include` 里有几千个文件，包含 `ATen/`、`torch/`、`c10/` 头文件的只有两个：`dcp_lse_reduce.cu` 要用 PyTorch 的 NCCL 对称内存类，只能在用户机器上对着装好的 `torch` 现场编译；另一个是 Kimi Delta Attention kernel 的绑定头文件；
- 所以除了这种例外，FlashInfer 编出来的 `.so` 不链接 libtorch，`requirements.txt` 里的 `torch` 也不写版本：kernel 核心不依赖框架，只有 Python 这一层薄薄的绑定把 `torch.Tensor` 转成张量视图；
- TE 是同一个结构：核心库 `libtransformer_engine` 的头文件 `transformer_engine/common/include/transformer_engine/normalization.h` 用 `extern "C"` 包住 `nvte_rmsnorm_fwd` 等函数，PyTorch 绑定 `transformer_engine_torch` 与 JAX 绑定 `transformer_engine_jax` 都调用这组 C 函数。

把一个 vLLM v0.35.0 环境里这几个包的依赖画出来，按四层排开：

![一个 vLLM v0.35.0 环境里各包的依赖，按四层排开](/img/in-post/operator-library-layering-and-ownership-deps.svg)

**说明**：

- 实线是写进 wheel 元数据的依赖：vLLM 用 `==` 钉住 `torch` 和 `flashinfer-python`，`torch` 用 `==` 把三个厂商库钉到补丁号。它们都从作用范围小的层指向作用范围大的层；
- 唯一向上的箭头是 FlashInfer 的 Python 绑定指向 `torch`，而且是虚线、不写版本：它只用 `torch.Tensor` 这个类型，kernel 核心本身不认识 PyTorch。所以同一个 FlashInfer wheel 能装进 vLLM 的 `torch` 2.14.0 环境，也能装进 SGLang 的 2.14.1 环境；
- 右边那条虚线是 vLLM 的 pynccl 越过框架和领域库，直接加载厂商库的 `libnccl.so.2`（第五章第 3 节）。

方向反过来的代价可以算出来。假如 FlashInfer 的 kernel 核心包含 ATen 头文件、按 libtorch 的 C++ 接口编译，编出的 `.so` 只能配它编译时用的那个 `torch`（libtorch 的 C++ 接口不承诺跨版本兼容，第五章第 5 节）。那么一个 FlashInfer 版本要为每个 `torch` 版本各发一个 wheel；钉 `torch==2.14.0` 的 vLLM 和钉 `torch==2.14.1` 的 SGLang拿到的是两份不同的二进制，「被多个框架和引擎共用」就只剩源码层面的共用。

PyTorch 编进 ATen 的 FlashAttention，是另一种情况：**代码属于领域库，交付属于框架**。PyTorch 按 commit 钉住上游源码（v2.14.0 钉的是 `14c3779`），不维护自己的分支，编出来的 kernel 随 `torch` wheel 发布，修 bug 要等上游修好、PyTorch 再改子模块指针。vLLM 构建进自己 wheel 的 FlashAttention 分支也属于这种「领域库的代码、上层的交付」，区别是 vLLM 在 `vllm-project/flash-attention` 维护着自己的分支。两种做法的取舍是[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的内容。

### 3. 工具链是正交的一维

CUTLASS、Triton、CuTe DSL 这类东西本身不放任何算子，它们是写 kernel 的工具，任何一层都可以用。四层的库各自钉了自己的版本：

| 库（层） | CUTLASS | Triton 与 Python DSL |
|---|---|---|
| vLLM v0.35.0（引擎专属） | v4.7.1（`CMakeLists.txt` 的 `CUTLASS_REVISION`） | 运行用 `torch` 带来的 Triton；`triton_kernels` 取自 Triton v3.5.1 源码；`nvidia-cutlass-dsl[cu13]==4.8.0` |
| `sglang-kernel` 0.4.11（引擎专属） | `57e3cfb`（2025-09-16 的提交） | `nvidia-cutlass-dsl[cu13]==4.8.0`（SGLang 的 `pyproject.toml`） |
| PyTorch 2.14.0（框架与编译器） | v4.6.1（`third_party/cutlass`） | Triton 3.8.0（`.ci/docker/triton_version.txt`） |
| FlashInfer 0.7.6.post1（独立领域库） | `b46b16d`（2026-04-21 的提交） | `nvidia-cutlass-dsl>=4.8.0` |
| TE v2.18（独立领域库） | `57e3cfb`（2025-09-16 的提交） | — |

Table: 各库钉住的 kernel 工具链版本

一个 vLLM v0.35.0 进程里，同时装着按 CUTLASS v4.7.1 编的 vLLM 扩展和按另一个 CUTLASS 提交编的 FlashInfer kernel，这不冲突，而 `nvidia-cutlass-dsl` 却必须统一。差别在工具链被消费的方式：

- **编译期消费的工具链可以各钉各的**：CUTLASS 是只有头文件的 C++ 模板库，模板在各库自己的编译单元里展开，编进各自的 `.so`，运行时不存在一个「CUTLASS 库」需要加载；
- **运行期消费的工具链一个环境只能有一个版本**：Triton 和 [CuTe DSL](# "tip: NVIDIA 在 CUTLASS 4 里推出的 Python 写 kernel 的方式，pip 包名 nvidia-cutlass-dsl：用 Python 描述分块与数据搬运，运行时生成并编译成 GPU 代码。") 是 Python 包，kernel 在用户机器上由它们现场生成和编译。同一个环境只能装一个 `triton`、一个 `nvidia-cutlass-dsl`，所以 vLLM v0.35.0 与 SGLang v1.0.0 都钉 `nvidia-cutlass-dsl[cu13]==4.8.0`，Triton 的版本则由 `torch` 决定。

「只有头文件的模板库」是什么意思，用一个最小的 C++ 例子说明。CUTLASS 的 GEMM 是形如 `template <typename T, int TileM> struct Gemm { … };` 的类模板，整份代码都在头文件里。vLLM 的某个 `.cu` 写下 `Gemm<bfloat16, 128>` 时，编译器把模板按这组参数展开成一份具体代码，编进 vLLM 的 `.so`；FlashInfer 的 `.cu` 用它自己那份头文件展开，编进 FlashInfer 的 `.so`。编完之后，两份机器码各在各的文件里，运行时谁也不需要去找一个「CUTLASS 库」。Triton 正相反：`@triton.jit` 的函数第一次被调用时，才由当前环境里那一个 `triton` 包编译成 GPU 代码，换一个 `triton` 版本，生成的代码就可能不同。

![编译期消费与运行期消费的工具链在一个 vLLM v0.35.0 环境里的位置](/img/in-post/operator-library-layering-and-ownership-toolchain.svg)

**说明**：

- 左边是编译期消费：两个 `.so` 里各有一份按不同 CUTLASS 版本展开的代码，可以并存；
- 右边是运行期消费：`site-packages` 里每个包名只有一个目录，装第二个版本会把第一个替换掉。vLLM v0.35.0 用的 Triton 3.8.0 来自 `torch==2.14.0`（PyTorch v2.14.0 的 `.ci/docker/triton_version.txt`），vLLM 自己不能另选；
- 所以**两个都想用 CuTe DSL 的库必须在同一个版本上对齐**，这是工具链里唯一需要跨层协调的地方。vLLM v0.35.0 与 SGLang v1.0.0 钉同一个 `4.8.0`，FlashInfer 0.7.6.post1 写 `>=4.8.0`，在这一项上三者互不冲突。

**归属与生成方式也是正交的**。Megatron-LM 的 `swiglu`（Llama 没有 bias，走 `SwiGLUFunction`，前向调用的就是它）写在 `megatron/core/fusions/fused_bias_swiglu.py`，由 Megatron 维护，属于引擎专属；但它的函数用 `@jit_fuser` 装饰，`megatron/core/jit.py` 在 PyTorch ≥ 2.2 时把 `jit_fuser` 设成 `torch.compile`，最终跑的是 Inductor 生成的 Triton kernel。**谁维护定义决定层，谁生成代码只是工具链。**

### 4. 小结

- 四层按作用范围从大到小：硬件厂商库、独立领域库、框架与编译器、引擎专属；
- 给一次调用定层问三件事：实际代码在哪个 wheel、谁维护、几个使用方。接口由谁的私有数据结构决定（KV 写入的 `slot_mapping`），算子就归谁；
- 依赖只指向作用范围更大的层；领域库靠 C ABI 的核心加薄绑定做到不依赖框架；
- 工具链与分层正交：编译期消费的（CUTLASS）各钉各的，运行期消费的（Triton、CuTe DSL）一个环境只能有一个版本。

## 三、逐算子归属：一步 decode 与一步训练

### 1. 一步 decode 的算子来源

回到开头的例子：vLLM v0.35.0，两块 H100，TP=2，Llama 3 8B（隐藏维度 4096），bf16。vLLM 的默认优化级别是 `-O2`：开 Inductor 编译，`custom_ops` 为 `none`（`CustomOp` 一律走 `forward_native`）。`CustomOp` 是 vLLM 里一个算子类的基类，一个类同时带两种写法：`forward_native` 用 PyTorch 原语写，交给 Inductor 融合；`forward_cuda` 调 vLLM 自己的 CUDA kernel。`custom_ops` 为 `none` 就是一律用前者。`--enforce-eager` 关掉编译，这时走后者。为了看清配置怎样改变归属，表里并列了另外两种配置：

| 计算 | 默认（`-O2`，TP=2，融合 pass 启用且编译区间上界不超过融合上限） | 默认（`-O2`），TP=1 | `--enforce-eager`，TP=2 |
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

Table: 一步 decode 的算子来源：三种配置（vLLM v0.35.0，H100，Llama 3 8B，bf16）

把表中 TP=2 且发生融合的一层 decoder 按层排开，执行在四层之间来回跳：

![融合生效时一层 decoder 的 decode 步在四层之间的跳转（vLLM v0.35.0，H100，TP=2）](/img/in-post/operator-library-layering-and-ownership-decode-hops.svg)

**说明**：

- 一层 decoder 的十个步骤里，硬件厂商库占四步（四个投影），独立领域库占三步（attention 和两次融合的 all-reduce + 加残差 + RMSNorm），框架与编译器占两步（RoPE、SiluAndMul），引擎专属只占一步（KV 写入）；
- 引擎自己写的 kernel 只剩一个，但它是唯一读写 vLLM 分页 KV 布局的那一个。哪些算子留在引擎、为什么，是[《算子的放置判据》](/operator-placement-criteria.html)用「与引擎私有状态的耦合」来回答的；
- 32 层每层都这样跳一遍，层外还有嵌入（框架）、lm_head（厂商）、logits 汇集（厂商）和采样（领域库）。

### 2. 同一个 RMSNorm 落在三层

表里最值得看的一行是 RMSNorm。[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)讲过，vLLM 给 `rms_norm` 登记了几个可以互换的实现，每个叫一个 provider，按平台给的优先级表挑第一个能用的（这层机制叫 vLLM IR，上游已宣布弃用，v0.35.0 的 RMSNorm 仍走它）。开编译时默认优先级是 `["native"]`，由 Inductor 融合生成 kernel；不开编译时是 `["vllm_c", "native"]`，调 vLLM 自己的 CUDA kernel。TP=2 时还有第三种：vLLM 的编译 pass `AllReduceFusionPass` 在把 IR 算子换成具体实现之前，把「all-reduce 后面紧跟一个 RMSNorm」的子图整个换掉。

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusedAddRMSNormPattern（v0.35.0，节选）"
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

这里的「图」是 [FX](# "tip: PyTorch 的计算图表示 torch.fx.Graph：一串 Node，每个 Node 记一次算子调用（target）和它的参数，参数可以指向前面的 Node。torch.compile 把模型代码抓成 FX 图，再交给各个 pass 改写。") 图，pass 做的事是在图里找到两个相连的节点，换成一个新节点。把隐藏维度缩到 4、两张卡，代一组能手算的数：o_proj 在 rank 0 上算出部分和 `[1, 0, 1, 1]`，rank 1 上是 `[0, 1, 1, 1]`；残差是 `[0, 1, 1, 2]`，RMSNorm 的权重全是 1，eps 为 1e-5。

1. all-reduce：两卡相加，两张卡都得到 `[1, 1, 2, 2]`；
2. 加残差：`[1, 1, 2, 2] + [0, 1, 1, 2] = [1, 2, 3, 4]`，这是新的残差；
3. RMSNorm：平方的均值 (1 + 4 + 9 + 16) / 4 = 7.5，`rstd = 1 / sqrt(7.5 + 1e-5) = 0.36515`，输出 `[1, 2, 3, 4] × 0.36515`，转成 bf16 是 `[0.36523, 0.73047, 1.09375, 1.46094]`（PyTorch 2.2.2 CPU 实算），和[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里那一行 `x = [1, 2, 3, 4]` 是同一组数。

替换前后，这一个 rank 上的 FX 图和缓冲区是这样的：

![AllReduceFusionPass 替换前后一个 rank 上的 FX 图与缓冲区（玩具：hidden 4，两卡）](/img/in-post/operator-library-layering-and-ownership-fx-replace.svg)

**说明**：

- 替换前两个节点：`vllm.all_reduce` 产生一个新张量，`vllm_ir.fused_add_rms_norm` 再读它。两个节点之间这个张量要写进显存、再读出来；
- 替换后一个节点：`auto_functionalized` 是 PyTorch 在函数式的 FX 图里表示「这个算子会原地改写参数」的包装，`flashinfer_trtllm_fused_allreduce_norm` 注册时声明会改写 `allreduce_in` 和 `residual`。它把 RMSNorm 的结果写回 `allreduce_in`、把相加结果写回 `residual`，`getitem 1`、`getitem 2` 取出的就是这两个缓冲区；
- 真实规模下（batch 64，隐藏维度 4096，bf16），每个张量 64 × 4096 × 2 B = 512 KiB。按每个张量读写一遍算：替换前 all-reduce 读 input、写新张量，RMSNorm 读这个新张量和残差、写两个输出，共 6 × 512 KiB = 3 MiB；替换后读 input 和残差、写两个输出，共 2 MiB，少一次 kernel 启动（两者都不算卡间通信）。Llama 3 8B 一步 decode 有 65 处潜在匹配点：64 处带残差（每层 attention 和 MLP 输出各一次，最后一层的 MLP 输出接模型末尾的归一化），按上述模型合计约少读写 64 MiB；另 1 处是 embedding 的 all-reduce 接首层无残差 RMSNorm。后者走另一条模式，要建立零残差并写独立的归一化结果，不能套用这笔流量估算。实际 kernel 启动数以 trace 为准。

这个 pass 只在 `-O2` 及以上、并且 `enable_allreduce_rms_fusion` 返回真时打开。它的条件写在 `vllm/config/vllm.py`：

```python title="vllm/config/vllm.py：enable_allreduce_rms_fusion 的 CUDA 分支（v0.35.0，节选）"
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

Table: H100 上 all-reduce 与 RMSNorm 融合的大小上限（Llama 3 8B，bf16，融合 pass 已启用）

上限折算成 token 数，是 pass 初始化时算的：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：AllReduceFusionPass.__init__ 与 is_applicable_for_range（v0.35.0，节选）"
element_size = torch.tensor([], dtype=self.model_dtype).element_size()
# !ref max-tok +4
self.max_token_num = max_size // (self.workspace_hidden_dim * element_size)
self.max_token_num = min(
    self.max_token_num, config.scheduler_config.max_num_batched_tokens
)
...
def is_applicable_for_range(self, compile_range: Range) -> bool:
    ...
    # !ref range-check
    return bool(compile_range.end <= self.max_token_num)
```

**说明**：

- [上限](#max-tok)是「字节上限 ÷ 每个 token 的字节数」（`workspace_hidden_dim` 就是隐藏维度；带草稿模型时取两个模型里较宽的），再和 `max_num_batched_tokens`（一步最多处理的 token 数）取小。H100 80 GB 上以 API 服务方式启动时，后者默认 8192（`vllm/engine/arg_utils.py`），TP=2 时两者正好都是 8192；TP=8 时是 0.5 × 1024 × 1024 / 8192 = 64；
- vLLM 按 token 数把输入划成几个编译区间，每个区间各编一张图。`_set_compile_ranges` 会把这个 token 数加进区间的端点，[只有区间上界不超过上限](#range-check)的那张图才做替换。所以 TP=8 时 batch 64 的图里有 FlashInfer 的融合 kernel，batch 65 到 128 的图里没有；
- pass 只为 eps 等于 1e-5 和 1e-6 两个值注册了模式（`register_patterns` 里的 `for epsilon in [1e-5, 1e-6]`）。Llama 3 的 `rms_norm_eps` 是 1e-5，能匹配；一个 eps 取别的值的模型，这次替换不会发生，RMSNorm 留给 Inductor。

于是同一块 H100 上的同一个 RMSNorm，按配置落在三层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：H100 上一次 RMSNorm 按配置落到哪一层（vLLM v0.35.0）
flowchart TB
    S["<b>post_attention_layernorm(x, residual)</b>"] --> O{"开编译吗"}
    O -- "否：--enforce-eager" --> E["<b>引擎专属</b><br/>• vllm_c provider<br/>• torch.ops._C.fused_add_rms_norm"]
    O -- "是" --> T{"优化级别 ≥ -O2、TP > 1 且装了 FlashInfer 吗"}
    T -- "否" --> F["<b>框架与编译器</b><br/>• native provider<br/>• Inductor 生成的 Triton kernel"]
    T -- "是" --> M{"编译区间的上界 ≤ 融合上限吗"}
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
- **归属要按调用点和配置说**。「vLLM 的 RMSNorm 归谁维护」没有唯一答案；H100、TP=2 时，要看融合 pass 是否启用、编译区间上界是否在融合上限内、调用点是否匹配；三项都满足才归 FlashInfer 团队；
- 这也是为什么出了数值问题、性能问题，第一步总是确认那一次调用实际跑的是哪个实现：vLLM 的 `VllmIRLoweringPass` 把选中结果记在 `selected_impls` 里，`AllReduceFusionPass` 结束时在 debug 日志里记下替换了几处。怎样观测选择结果，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

**归属认错的后果：改了代码却没有任何效果**。一个常见的场景：kernel 团队在 vLLM 的 `csrc` 里优化了 `fused_add_rms_norm` 的 CUDA kernel，用默认配置、TP=2 起服务测性能，数字一点没变。原因要到编译后的图里找：65 处 RMSNorm 前各有一次 all-reduce。融合 pass 启用且编译区间上界不超过融合上限时，匹配到的节点由 FlashInfer 执行；pass 未启用、区间超限或模式未匹配时，默认的 IR 实现由 Inductor 生成。两种情况都轮不到 `vllm_c` provider。排查步骤：

1. 用 `VLLM_LOGGING_LEVEL=DEBUG`（默认是 `INFO`，`vllm/envs.py`）重启，在日志里找三行。`Flashinfer max size: 64 MB, Maximal number of tokens used by Flashinfer Allreduce Fusion: 8192` 说明融合 pass 打开了，以及它的 token 上限；`Replaced N patterns` 是 `AllReduceFusionPass` 在一张图里替换了几处；`Selected implementations: rms_norm=…` 是 `VllmIRLoweringPass` 给图里剩下的 IR 算子选了哪个 provider；
2. 如果第一行没出现，而出现了 `AllReduce fusion pass is disabled for tp_size <= 1.` 或 `Flashinfer is not installed or comm module not found` 一类警告，说明 pass 没打开，原因就在警告里；
3. 要测引擎自己的 kernel，就让执行落回引擎专属层：加 `--enforce-eager`。只关这一个 pass（`--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`）不够，编译还开着，RMSNorm 会落到 Inductor 生成的 kernel 上；这个开关适合用来判断问题是不是出在 FlashInfer 的融合 kernel 里。

反过来，FlashInfer 的融合 kernel 算错了，报给 vLLM 改 `csrc` 也修不好：要报给 FlashInfer，修好后再等 vLLM 改钉版本（第四章第 3 节）。**先按调用点定层，再决定改哪份代码、找哪个团队**。

### 3. 一步训练的两种分层

[《训练侧算子》](/training-side-operators.html)里的两种做法，torchtitan 只用 PyTorch 自带的算子，Megatron-LM 再加一个 TE。把同一步训练按执行顺序排开，每一格涂上它所属那一层的颜色：

![同一步训练的两种分层：torchtitan 与 Megatron-LM + TE 每个算子归哪一层](/img/in-post/operator-library-layering-and-ownership-train-layers.svg)

左边一列几乎全是框架的蓝色，右边一列绿色（领域库）和红色（引擎）占了大半，两列底下都落在同样的厂商库上。每一格具体是谁：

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

- **两种训练做法是两种分层策略**：torchtitan 几乎把一切放在框架层；Megatron-LM 把最重的三块（归一化加投影、attention、优化器）交给 TE，自己留下 SwiGLU、词表切分的交叉熵这类融合，`megatron/core` 下有 33 个文件导入 TE；
- SDPA 这一格要拆开看：SDPA 的后端选择在框架层，它选中的 cuDNN 后端在厂商层，FlashAttention 后端是第二章第 2 节说的「领域库的代码、框架的交付」；
- Apex 是 NVIDIA 维护的 PyTorch 扩展库，被多个训练框架使用，归独立领域库。Megatron 的优化器三级回退，前两级都在领域库，最后一级才回到框架。

两种分层各换来什么、付出什么：

| | torchtitan：全放框架层 | Megatron-LM + TE：重算子交给领域库 |
|---|---|---|
| 换来 | 算子的依赖只有一个 `torch`，出了问题先查一个仓库<br/>`torch.compile` 能跨算子融合，换激活、换归一化不用等别人<br/>PyTorch 支持的硬件都能跑 | 线性层和 attention 都有 FP8，scale 有几种定法可选<br/>归一化和投影并成一次调用，少一次中间结果的读写<br/>TE 约 4 周一版，新 GPU 的 kernel 不用等 PyTorch 的 8 周 |
| 付出 | 归一化和投影不会并成一次调用，保存什么由自动求导和分区器决定<br/>FP8 要另装 torchao，只替换线性层<br/>改进要等 PyTorch 约 8 周一版 | `torch`、TE、Megatron-LM 三个版本要互相配得上，代码里 120 处 `is_te_min_version`<br/>TE 的 kernel 只面向 NVIDIA GPU<br/>融合边界由 TE 定，模型改一处归一化，就要等 TE 支持或退回不融合的写法<br/>checkpoint 多一份 `_extra_state` |
| 适合 | 模型结构还在变、要跨硬件、想读懂全部代码 | 结构固定的大规模预训练，单位时间的算力最值钱 |

Table: 两种训练分层各换来什么、付出什么

拿一个改动比较一下：**把 RMSNorm 的 eps 改成每层一个可学习的参数**。

- torchtitan 一侧：在模型代码里用 PyTorch 原语写新的归一化，自动求导给出反向，`torch.compile` 把它和相邻算子融合，当天就能训；
- Megatron-LM + TE 一侧：归一化在 TE 的 `LayerNormLinear` 里面，`eps` 是构造时传进去的一个数。要么等 TE 加这个参数再发版，要么把归一化拆出来自己写、投影改用 TE 不带归一化的 `Linear`，这一层就少了那次融合。

**放进领域库，换来的是成熟、更快的 kernel，付出的是改动的自由**。这和推理侧把 all-reduce + RMSNorm 交给 FlashInfer 是同一笔交易。

优化器这一格由什么决定，看 Megatron-LM 的导入代码：

```python title="megatron/core/optimizer/__init__.py：优化器的三级回退（core_v0.18.0，节选）"
try:
    # !ref opt-te +1
    from transformer_engine.pytorch.optimizers import FusedAdam as Adam
    from transformer_engine.pytorch.optimizers import FusedSGD as SGD
except ImportError:
    try:
        # !ref opt-apex +1
        from apex.optimizers import FusedAdam as Adam
        from apex.optimizers import FusedSGD as SGD
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            f'Falling back to Torch optimizers.'
        )
        # !ref opt-torch +2
        from torch.optim import SGD
        from torch.optim import AdamW as Adam
```

节选去掉了 `USING_PYTORCH_OPTIMIZER` 的三处赋值和三行注释，警告字符串折成了两段。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：import megatron.core.optimizer 时优化器按装了哪个包三选一，落到不同的层
flowchart TB
    S["<b>import megatron.core.optimizer</b><br/>• 执行模块顶部的两层 try / except<br/>• 结果绑定到模块级名字 Adam、SGD"]
    Q1{"导入 TE 成功？"}
    Q2{"导入 Apex 成功？"}
    T["<b>TE 的 FusedAdam（领域库）</b><br/>• 来自 transformer_engine.pytorch.optimizers<br/>• USING_PYTORCH_OPTIMIZER = False"]
    A["<b>Apex 的 FusedAdam（领域库）</b><br/>• 来自 apex.optimizers<br/>• USING_PYTORCH_OPTIMIZER = False"]
    P["<b>PyTorch 的 AdamW（框架）</b><br/>• 来自 torch.optim<br/>• USING_PYTORCH_OPTIMIZER = True<br/>• 日志先打出 Falling back to Torch optimizers 警告"]
    S --> Q1
    Q1 -- "成功" --> T
    Q1 -- "ImportError" --> Q2
    Q2 -- "成功" --> A
    Q2 -- "ImportError" --> P
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef fw fill:#e3f2fd,stroke:#1565c0
    class T,A dom
    class P fw
```

**说明**：

- 选择发生在 `import megatron.core.optimizer` 的那一刻，依据只是「哪个包装着」：装了 TE 就用 [TE 的](#opt-te)，没装 TE 装了 Apex 就用 [Apex 的](#opt-apex)，都没装才用 [PyTorch 的](#opt-torch)。**这一格的归属由部署环境决定，不由代码决定**；
- 三者是同一个算法（Adam 加解耦的权重衰减），层不同、维护者不同、性能和数值细节也可能不同。同一份训练脚本在两个镜像里跑，一个装了 TE、一个没装，优化器就来自两个团队；
- 排查：训练日志里出现 `Transformer Engine and Apex are not installed. Falling back to Torch optimizers.`，就说明这一格落到了框架层。要确认用的是哪一个，在训练进程里打印 `megatron.core.optimizer.Adam.__module__`，得到的模块路径（`transformer_engine.pytorch.optimizers…`、`apex.optimizers…` 或 `torch.optim…`）就是答案。

### 4. 小结

- 默认配置下一层 decoder 的十个步骤分属四层，相邻两步之间九次换层，引擎自己的 kernel 只剩 KV 写入；
- 同一个 RMSNorm 按配置落在引擎、框架、领域库三层，归属要按调用点和配置说；认错了层，改代码不生效、报错找错团队，先用 `VLLM_LOGGING_LEVEL=DEBUG` 的日志确认实际执行的是谁；
- torchtitan 与 Megatron-LM 是两种分层策略：一个几乎全在框架层，换来一个依赖和随意改模型的自由；一个把重算子交给领域库 TE，换来融合 kernel 与完整的 FP8 支持，付出版本匹配和改动自由。Megatron 的优化器在导入时按「装了哪个包」三选一，归属由部署环境决定。

## 四、各层的维护者与发版节奏

> **vLLM v0.35.0 跑起来用的 NCCL 是哪个版本、哪天发布的？[^q3]**

### 1. 用 tag 日期算发版间隔

下表取每个库最近几个版本线 tag 所指提交的日期（UTC），算相邻两个版本的间隔。cuBLAS、cuDNN 闭源，没有公开的 git tag，厂商层用开源的 NCCL 代表；GitHub Release 的发布日可能比 tag 的提交日晚几天（vLLM v0.35.0 的 Release 在 2026-12-08 发布，tag 指向 12-07 的提交）。

| 库（层） | 最近的版本与日期 | 相邻间隔（天） | 平均间隔 |
|---|---|---|---:|
| NCCL（厂商） | 2.28.3（2025-09-02）<br/>2.29.2（2025-12-24）<br/>2.30.3（04-15）<br/>2.31.2（08-11）<br/>2.32.3（09-17） | 113、112、118、37 | 约 14 周 |
| PyTorch（框架） | 2.12.0（05-11）<br/>2.13.0（07-03）<br/>2.14.0（08-26）<br/>2.15.0（10-28）<br/>2.16.0（12-11） | 53、54、63、44 | 约 8 周 |
| TE（领域库） | v2.18（08-04）<br/>v2.19（09-04）<br/>v2.20（09-30）<br/>v2.21（10-30）<br/>v2.22（12-04） | 31、26、30、35 | 约 4 周 |
| FlashInfer（领域库） | 0.7.2（10-15）<br/>0.7.3（11-04）<br/>0.7.4（11-11）<br/>0.7.5（11-18）<br/>0.7.6（11-25）<br/>0.7.7（12-10） | 20、7、7、7、15 | 约 1.5 周 |
| vLLM（引擎） | v0.31.0（10-02）<br/>v0.32.0（10-17）<br/>v0.33.0（10-31）<br/>v0.34.0（11-14）<br/>v0.35.0（12-07） | 15、14、14、23 | 约 2 周 |
| SGLang（引擎） | v0.5.20（09-18）<br/>v0.5.21（09-30）<br/>v0.5.22（10-14）<br/>v0.5.23（10-29）<br/>v1.0.0（11-30） | 12、14、15、32 | 约 2.5 周 |

Table: 各层代表库的发版间隔（tag 所指提交的日期，2026 年除特别注明）

表里每个日期都能自己复核：[tag](# "tip: git 里给某个提交起的固定名字，发版时打一个，例如 v0.35.0。tag 指向的提交就是这一版的源码。") 指向一个提交，在库的源码检出里运行 `git log -1 --format=%cs v0.35.0`，打印的就是那个提交的日期（vLLM 这一行得到 2026-12-07）。相邻两版的日期相减就是间隔：vLLM v0.33.0（10-31）到 v0.34.0（11-14）是 14 天。

**说明**：

1. **越往下越慢**：厂商库约 14 周一个小版本，框架约 8 周，领域库 1.5 到 4 周，引擎 2 周出头；
2. **领域库内部差别很大**：TE 跟训练框架的节奏，一个月一版；FlashInfer 跟推理引擎的节奏，常常一周一版，中间还插 `.post` 补丁（vLLM v0.35.0 钉的 0.7.6.post1 就是 12-03 的一个补丁）；
3. 两个推理引擎平时都是两周一版，最近一版都隔得更久：vLLM v0.35.0 用了 23 天，SGLang 的 1.0 用了 32 天。

### 2. 下层的版本经上层钉版本才到达引擎

一个库的新版本发出来，不等于上层的用户能用上。它要沿着依赖，被上一层写进自己的版本约束、再随上一层发版：

![2026 年 9 月到 12 月各库的发版时间线与钉版本关系](/img/in-post/operator-library-layering-and-ownership-release-timeline.svg)

**说明**：

- 圆点是版本线上的 tag，小竖线是补丁或 `.post` 版本；带圈的是被上层钉住的那一版，红字写明被谁钉，钉的版本在图左边界之外的用「←」标出；
- vLLM v0.35.0（12-07）钉 `flashinfer-python==0.7.6.post1`（12-03），中间只隔 4 天。这个间隔时长时短：从 v0.28.0 到 v0.35.0 的八版，钉住的 FlashInfer 发布 3 到 18 天之后，vLLM 才发版。SGLang v1.0.0（11-30）钉 0.7.4（11-11），隔 19 天，当时更新的 0.7.6 已经发布 5 天，没有被采用；
- vLLM v0.35.0 钉 `torch==2.14.0`（08-26），在图的左边界之外。2.15.0 在 10-28 就发布了，vLLM 隔了 40 天的这一版仍然没有换；SGLang v1.0.0 钉的 2.14.1 也不是最新；
- NCCL 走得最远：PyTorch 2.14.0 的 CUDA 13.0 wheel 钉 `nvidia-nccl-cu13==2.30.7`，这一版的 tag 在 2026-06-04；图里 NCCL 那三个更新的版本，都还没有随 PyTorch 到引擎手里。TE 一行也一样：Megatron-LM core_v0.18.0 的开发环境钉的是 05-29 的 v2.16。

把 NCCL 这条链算出来：

| 环节 | 版本 | 日期 | 与上一环的间隔 |
|---|---|---|---:|
| NCCL 发版 | 2.30.7 | 2026-06-04 | — |
| PyTorch 钉住它 | 2.14.0 的 CUDA 13.0 wheel | 2026-08-26 | 83 天 |
| vLLM 第一次钉住这个 PyTorch | v0.33.0 | 2026-10-31 | 66 天 |
| 本文用的 vLLM | v0.35.0，仍钉 PyTorch 2.14.0 | 2026-12-07 | 37 天 |

Table: NCCL 2.30.7 到达 vLLM v0.35.0 的路径

NCCL 2.30.7 发布 149 天之后，才第一次随 vLLM 到用户手里；到 v0.35.0 那天它已经发布 186 天，这期间 NCCL 又发了 2.31.2、2.32.3、2.32.6、2.32.7 四个版本。**下层的新版本到达引擎的延迟，是沿途每一层钉版本延迟的和**。

一台机器上的 NCCL 版本，有三个地方可以看：

1. pip 装的 wheel：`pip show nvidia-nccl-cu13` 的 `Version` 一行，按上表是 `2.30.7`；
2. PyTorch 编译时用的 NCCL：`python -c "import torch; print(torch.cuda.nccl.version())"`，打印 `(2, 30, 7)`。它返回的是编译 PyTorch 时 `nccl.h` 里的版本常量（`torch/csrc/cuda/nccl.cpp` 的 `version()`），不是运行时加载的库；PyTorch 的 CI 保证它和第 1 条一致（第五章第 2 节的 `validate_nccl_dep_consistency`）；
3. vLLM 的 pynccl 实际加载的库：TP > 1 时 rank 0 的启动日志里有一行 `vLLM is using nccl==2.30.7`。这个字符串由 `ncclGetVersion` 返回的整数拆出来：NCCL 把版本编码成 主版本 × 10000 + 次版本 × 100 + 补丁号，2.30.7 就是 23007，pynccl 取第 1 位、第 2–3 位、第 4–5 位得到 `2.30.7`。

第 3 条是运行时真正调到的版本。它和前两条不一致，先查是不是设了 `VLLM_NCCL_SO_PATH`（下一节）：设了它，pynccl 用的就不是 `torch` 钉住的那一版。

### 3. 节奏差决定改动要等多久

把发版节奏和钉版本的延迟放在一起，就能估算一个改动落在哪一层、要等多久才能到用户手里：

| 改动落在 | 用户拿到它要经过 | 粗略的等待 |
|---|---|---|
| 引擎专属（vLLM `csrc`） | vLLM 下一个版本 | 2 到 3 周以内 |
| 独立领域库（FlashInfer） | FlashInfer 发版，vLLM 改钉版本，vLLM 发版 | 1 到 5 周（FlashInfer 1 到 2 周一版，再等 3 到 18 天随 vLLM 发出） |
| 框架与编译器（PyTorch） | PyTorch 发版，vLLM 改 `torch==`，vLLM 发版 | 2 到 4 个月（PyTorch 8 周一版，2.14.0 又过了 66 天才进 vLLM） |
| 硬件厂商库（NCCL） | NCCL 发版，PyTorch 改 wheel 依赖，PyTorch 发版，vLLM 改 `torch==` | 本例 149 天 |

Table: 一个改动落在不同层时，到达 vLLM 用户的路径与等待

这张表就是《算子的放置判据》里「发版与交付节奏」这条判据的来源：一个要随新模型每两周改一次的算子，放进十几周一版、再经两次钉版本才到引擎的厂商库，模型一改就要等几个月。

**一个完整的判断**：vLLM v0.35.0 上线后发现，默认配置 TP=2 时某个模型的 RMSNorm 输出不对，要在两周内让用户拿到修复。

1. 先按调用点定层：用 `Replaced N patterns` 和 trace 确认出问题的调用走了 FlashInfer 的 `allreduce_fusion`：H100、TP=2 的 `-O2` 配置仍须开启融合 pass、编译区间上界不超过融合上限，且该调用点匹配模式。若确认走了融合，出问题的代码在独立领域库；
2. 正路是修 FlashInfer：FlashInfer 发版（1 到 2 周一版），vLLM 把 `flashinfer-python==0.7.6.post1` 改成新版本，再随 vLLM 发版（又是 2 周左右）。按上表要 1 到 5 周，两周的期限没有把握；
3. 所以先在引擎这一层止血：vLLM 下一版对受影响的配置关掉这个 pass（`fuse_allreduce_rms` 为假），RMSNorm 落回 Inductor 生成的实现，两周左右到用户手里；FlashInfer 修好、vLLM 改钉版本之后，再把 pass 打开。
4. 比 vLLM 发版更快的是部署者自己：`fuse_allreduce_rms` 是 `PassConfig` 的字段，默认值 `None`，`-O2` 只在它仍为 `None` 时填进默认值（`vllm/config/vllm.py` 的 `_set_config_default`）。所以启动参数里写 `-cc '{"pass_config": {"fuse_allreduce_rms": false}}'`（`-cc` 是 `--compilation-config` 的简写），当天就绕过融合 kernel，不等任何一方发版。

![TP=2 的 RMSNorm 出错时，止血与修复各自到达用户的时间](/img/in-post/operator-library-layering-and-ownership-fix-vs-stopgap.svg)

**说明**：

- 横轴是发现问题之后的周数，按第四章第 1 节的节奏画：vLLM 约 2 周一版，FlashInfer 1 到 2 周一版，图里按慢的画。第 2 周的期限之前，能到用户手里的只有上面两行：部署者改启动参数（第 0 天）和 vLLM 下一版的止血；
- 修复要串过两个发版单位：FlashInfer 发版之后，vLLM 才能把 `flashinfer-python==0.7.6.post1` 改成新版本，再等自己的下一版，顺利时第 4 周到达，FlashInfer 或 vLLM 的排期错过一班就拖到第 6 周；
- 修复到达之后，vLLM 重新打开 pass，部署者也该删掉启动参数里的覆盖：留着它，这个配置就一直拿不到融合带来的收益。

结论：**修复写在出错的那一层，止血写在离用户最近的那一层**。如果反过来，把引擎急着要的改动直接提进 PyTorch（比如在 Inductor 里为某个模型加特判），按上表要等 2 到 4 个月才回到 vLLM 用户手里，而且这段特判从此由 PyTorch 团队维护、服务所有 PyTorch 用户，作用范围和维护者都错了位。

引擎也留了绕过这条长链的口子：vLLM 的 `find_nccl_library` 先看环境变量 `VLLM_NCCL_SO_PATH`，设了就加载指定的 `libnccl.so`，不用 `torch` 带来的那个。代价是这时 vLLM 自己的 pynccl 和 PyTorch 的 `torch.distributed` 可能用着两个不同版本的 NCCL，兼容性由部署者负责。

### 4. 小结

- 发版间隔越往下越长：厂商约 14 周、框架约 8 周、领域库 1.5 到 4 周、引擎 2 周出头；
- 下层版本到达引擎的延迟是沿途钉版本延迟之和：vLLM v0.35.0 默认的 NCCL 已经发布 186 天；
- 改动落在哪一层，决定它多久能到用户手里；修复写在出错的那一层，止血写在离用户最近的那一层：部署者当天就能用 `-cc` 关掉出错的 pass，vLLM 下一版再默认关掉。

## 五、层间的契约签成什么形式

> **FlashInfer 的 MoE 专家并行后端 `nccl_ep` 在 Blackwell GPU 上需要 NCCL ≥ 2.30.7，它为什么不把这个下限写进安装依赖？[^q4]**

### 1. 四种契约形式

**契约**是上层对下层的假设：「我这样调用你，你给我这样的结果」。假设只写在文档里，下层一改，上层要到出错才知道；写成机器能检查的形式，就能在某个固定的时刻被拦下来。其中一种形式是 **ABI**（Application Binary Interface，应用二进制接口）：编译好的 `.so` 之间怎么互相调用，包括函数的符号名、参数按什么顺序和大小放进寄存器或栈、结构体的内存布局。源码层面的 API 不变，ABI 也可能变（例如给一个 C++ 类加了一个成员，所有按旧布局编译的调用方都会读错位置）。

层与层之间的契约，在源码里落成四种形式：

| 契约形式 | 写在哪里 | 什么时候检查 | 例子 |
|---|---|---|---|
| 精确的 wheel 版本（`==`） | `requirements`、`pyproject.toml`、wheel 元数据 | 安装时，由 pip 解析 | PyTorch 2.14.0 钉 `nvidia-nccl-cu13==2.30.7`<br/>vLLM 钉 `torch==2.14.0`、`flashinfer-python==0.7.6.post1`<br/>TE 元包钉 `transformer_engine_torch==2.18.0` |
| 版本范围加运行时探测 | 依赖里只写下限或不写；代码里查已安装的版本 | 安装时只查范围，其余到运行时 | Megatron-LM 的 `te` 可选依赖不写版本，代码里 120 处 `is_te_min_version`<br/>FlashInfer 的 `torch` 不写版本，NCCL 下限在运行时检查 |
| C ABI | C 头文件里的函数签名 | 加载 `.so`、查找符号时 | vLLM 的 pynccl 用 ctypes 声明 21 个 NCCL 函数<br/>TE 的 `nvte_*` 函数<br/>FlashInfer 的 TVM FFI 导出 |
| 算子 schema 与 Python API | schema 字符串；Python 函数签名 | schema 在注册时；Python API 在调用时 | `_C_cache_ops::reshape_and_cache_flash` 的 schema<br/>`flashinfer.sampling.top_k_top_p_sampling_from_logits` |

Table: 层间契约的四种形式

下面按层间的边界逐个看。

### 2. 厂商库与框架：精确的 wheel 版本

PyTorch 的每个 CUDA wheel 都把厂商库钉死到补丁号，写在 `.github/scripts/generate_binary_build_matrix.py`：

```python title=".github/scripts/generate_binary_build_matrix.py：CUDA 13.0 wheel 的厂商库依赖（PyTorch v2.14.0，节选）"
PYTORCH_EXTRA_INSTALL_REQUIREMENTS = {
    "13.0": (
        "cuda-toolkit[nvrtc,cudart,cupti,cufft,curand,cusolver,"
        "cusparse,cublas,cufile,nvjitlink,nvtx]==13.0.3; ... | "
        "nvidia-cudnn-cu13==9.24.0.43; platform_system == 'Linux' | "
        "nvidia-nccl-cu13==2.30.7; platform_system == 'Linux' | "
        ...
    ),
}
```

源文件里每个依赖是一整行字符串，这里把 `cuda-toolkit` 那一行折成两段；省略号处是 cuSPARSELt、NVSHMEM 等其余依赖和平台条件。

**说明**：

- cuBLAS 不单独出现，它是 `cuda-toolkit` 的一个 extra（`cublas`），版本跟着 CUDA 工具包走（13.0.3）；
- 同一个文件末尾在导入时执行 `validate_nccl_dep_consistency`：NCCL 的 wheel 版本必须和构建时用的 NCCL 源码 tag 一致，不一致就抛 `RuntimeError`。**框架用 `==` 把厂商库钉死，并在自己的 CI 里检查钉的版本和编译时用的版本是同一个**。

钉死的代价落在领域库身上。FlashInfer 的 `nccl_ep` 后端在 Blackwell 上要 NCCL ≥ 2.30.7，而当时引擎用的 PyTorch 2.13.0 钉的是 `==2.29.7`。它的 `requirements.txt` 里有一段注释，讲为什么不敢写这个下限：

```text title="requirements.txt：FlashInfer 为什么不把 NCCL 写进基础依赖（v0.7.6.post1，节选）"
# nvidia-nccl-cu13 is deliberately NOT a base dep: torch's cu13 wheels pin it
# EXACTLY (e.g. ==2.29.7), so any floor here (>=2.30.7 for B200 EP) makes the
# resolver evict torch — on aarch64 it backtracks all the way to the CPU-only
# torch 2.10.0 wheel. torch supplies libnccl; the >=2.30.7 B200 floor is
# enforced at runtime in flashinfer/moe_ep/core/validation/common.py
```

**说明**：

- `torch` 2.13.0 已经把 NCCL 钉成 `==2.29.7`，FlashInfer 再要求 `>=2.30.7`，两个约束无解，pip 只好去找别的 `torch` 版本，最后可能退到一个只有 CPU 的旧版本；
- 所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限检查挪到运行时，只在真正用到 MoE 专家并行（EP）的 `nccl_ep` 后端、而且跑在 Blackwell 上时才报错。**厂商库的版本由框架这一层拥有，领域库只能在运行时探测**；
- PyTorch 2.14.0 换成 `==2.30.7` 之后，这一处冲突不存在了，FlashInfer 0.7.6.post1 仍然不写下限：下次要用 2.31 的功能，同样的问题会再来一遍；
- 这也是第四章 NCCL 那条长链的根源：在一个装了 `torch` 的环境里，厂商库的版本只有一个来源。

pip 安装时做的事，是给每个包名找一个版本，同时满足所有包对它的约束；找不到就回头换掉别的包的版本再试（回溯）。把 `nvidia-nccl-cu13` 的几个版本排在一条线上，两个约束各自允许的范围一目了然：

![nvidia-nccl-cu13 的版本约束求交（版本不按比例）](/img/in-post/operator-library-layering-and-ownership-pip-conflict.svg)

**说明**：

- `==2.29.7` 只允许一个点，`>=2.30.7` 允许 2.30.7 往右的一段，两者没有交点；
- 无解时 pip 不会报「FlashInfer 的约束不合理」，而是回头换 `torch`：找一个钉的 NCCL 不同、或者根本不依赖 NCCL 的 `torch`。FlashInfer 的注释写明，在 aarch64 上它一路退到了只有 CPU 的 torch 2.10.0；
- 这就是**把一个约束写错了层**的真实后果：NCCL 的版本归框架拥有，领域库在安装元数据里对它表态，结果是把框架从环境里挤了出去。

FlashInfer 把这个下限放在运行时，只在真正用到的地方检查：

```python title="flashinfer/moe_ep/core/validation/common.py：nccl_ep 的 NCCL 下限（v0.7.6.post1，节选）"
_NCCL_EP_BLACKWELL_MIN_NCCL = (2, 30, 7)

def _installed_nccl_version():
    try:
        # !ref probe-wheel +1
        parts = version("nvidia-nccl-cu13").split(".")[:3]
        return tuple(int(p) for p in parts)
    except Exception:
        pass
    try:
        # !ref probe-so +4
        lib = ctypes.CDLL("libnccl.so.2")
        out = ctypes.c_int()
        if lib.ncclGetVersion(ctypes.byref(out)) == 0:
            code = out.value
            return (code // 10000, (code // 100) % 100, code % 100)
    except Exception:
        pass
    return None

def validate_arch_for_backend(backend):
    ...
    # !ref ep-check +3
    if backend == "nccl_ep" and cc >= (10, 0):
        nccl_ver = _installed_nccl_version()
        if nccl_ver is not None and nccl_ver < _NCCL_EP_BLACKWELL_MIN_NCCL:
            raise MoEEpConfigError(...)
```

节选去掉了文档字符串、函数里的局部 import、CUDA 版本和 sm_90 的检查（`cc` 就在那里取得），报错信息折成了 `(...)`。

**说明**：

- 探测分两步：先读 pip 元数据里 [`nvidia-nccl-cu13` 的版本](#probe-wheel)，读不到（比如用的是镜像里自带的 NCCL）再[加载 `libnccl.so.2` 问它自己](#probe-so)。`ncclGetVersion` 返回 主 × 10000 + 次 × 100 + 补丁，2.30.7 是 23007，拆回 `(2, 30, 7)`；
- [只在 `nccl_ep` 后端、compute capability ≥ 10.0（Blackwell）时](#ep-check)比较。H100 是 9.0，不查这一项；B200 上，vLLM v0.35.0 默认装的 2.30.7 正好够，还停在 PyTorch 2.13.0（NCCL 2.29.7）的环境才会报错；
- 报错是 `MoEEpConfigError`，信息里直接给出修法：`pip install --no-deps 'nvidia-nccl-cu13>=2.30.7'`，并提醒确认加载的是这个 wheel 里的 `libnccl`。`--no-deps` 让 pip 只换这一个包、不去动 `torch`，代价是环境里的 NCCL 和 `torch` 钉的不再一致，后果由部署者负责。

**排查：装完一个包，`torch` 变成了 CPU 版**。症状是 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 打印的版本变了、第二项是 `False`。定位：安装前先用 `pip install --dry-run <包>` 看 pip 打算装什么、换掉什么，输出里出现 `torch` 的另一个版本就说明有约束冲突；再看新包的元数据里对 `nvidia-*` 或 `torch` 写了什么约束（`pip show <包>` 的 `Requires` 一行列出依赖名，版本约束在 wheel 的 `METADATA` 里）。修法：在同一条命令里把 `torch` 写成环境里原来的版本（如 `torch==2.14.0`），让 pip 无解时直接报错而不是回溯；冲突真实存在时，按上面 FlashInfer 的做法把下限挪到运行时。

### 3. 引擎直接签 C ABI：pynccl

vLLM 没有只通过 `torch.distributed` 用 NCCL，它用 [ctypes](# "tip: Python 标准库模块，能在运行时打开一个 C 的 .so 文件（ctypes.CDLL），按名字取出其中的函数，并由调用方声明参数类型和返回类型后直接调用，不需要写 C 扩展。") 直接加载 `libnccl.so.2`，按 `nccl.h` 的声明逐个绑定函数：

```python title="vllm/distributed/device_communicators/pynccl_wrapper.py：用 ctypes 声明 ncclAllReduce（v0.35.0，节选）"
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
- 契约在加载 `.so` 时被检查：符号找不到，`getattr` 当场抛 `AttributeError`；参数布局变了，ctypes 检查不出来，只会在调用时算错或崩溃。所以 pynccl 初始化时先调 [`ncclGetVersion`](#ver) 取实际加载的版本；
- 这个文件一共声明了 21 个函数。**跳过两层直接签 C ABI，这 21 个签名就由 vLLM 自己维护**：NCCL 哪天改了某个函数的参数布局，PyTorch 的 `torch.distributed` 会随 PyTorch 发版一起改好，vLLM 的 ctypes 声明却要自己发现、自己改。

加载和绑定发生在 `NCCLLibrary.__init__`：

```python title="vllm/distributed/device_communicators/pynccl_wrapper.py：NCCLLibrary.__init__（v0.35.0，节选）"
def __init__(self, so_file: str | None = None):
    # !ref find-so
    so_file = so_file or find_nccl_library()
    if so_file not in NCCLLibrary.path_to_dict_mapping:
        lib = ctypes.CDLL(so_file)
        NCCLLibrary.path_to_library_cache[so_file] = lib
    self.lib = NCCLLibrary.path_to_library_cache[so_file]

    if so_file not in NCCLLibrary.path_to_dict_mapping:
        _funcs: dict[str, Any] = {}
        for func in NCCLLibrary.exported_functions:
            try:
                # !ref bind +4
                f = getattr(self.lib, func.name)
                f.restype = func.restype
                f.argtypes = func.argtypes
                _funcs[func.name] = f
            except AttributeError:
                # !ref optional +1
                if func.name in ["ncclCommWindowRegister", "ncclCommWindowDeregister"]: ...
                elif func.name in ("ncclCommQueryProperties", "ncclGetLastError",
                                   "ncclCommSuspend", "ncclCommResume"):
                    continue
                raise
        NCCLLibrary.path_to_dict_mapping[so_file] = _funcs
    self._funcs = NCCLLibrary.path_to_dict_mapping[so_file]
```

节选去掉了 `CDLL` 外面那层打印错误信息的 `try`；两个窗口注册函数缺失时的处理（打印警告，ROCm 上 `continue`）折成了 `...`；四个可选函数原来分在三个 `elif` 里，这里并成一个。

![pynccl 加载 libnccl.so.2 后的对象：两个类级缓存与 _funcs 表（vLLM v0.35.0）](/img/in-post/operator-library-layering-and-ownership-pynccl.svg)

**说明**：

- [路径](#find-so)由 `find_nccl_library` 决定：环境变量 `VLLM_NCCL_SO_PATH` 有值就用它，否则 CUDA 上是 `libnccl.so.2`、ROCm 上是 `librccl.so.1`（`vllm/utils/nccl.py`）；
- 两个缓存都是类属性、按路径做键，同一个进程里多个通信器共用一份 `CDLL` 和一份 `_funcs`，21 个符号只查一次；
- [绑定](#bind)就是给 ctypes 的函数对象设上 `restype`、`argtypes`：之后调用时 ctypes 按这份声明把 Python 值转成 C 参数，**声明写错了，ctypes 照样按错的布局传**；
- 四个函数[缺了可以跳过](#optional)：`ncclCommQueryProperties` 在 2.29 之前没有，`ncclGetLastError` 只用来丰富报错信息，`ncclCommSuspend`、`ncclCommResume` 是 AMD 的 RCCL 没有的，调用前会先查有没有；两个对称内存窗口注册函数缺失时先打印警告，只在 ROCm 上跳过；其余缺一个就 `raise`。上层的 `PyNcclCommunicator` 把这个异常吞掉，置 `available = False`，pynccl 整个停用，vLLM 退回别的通信路径。

**排查：设了 `VLLM_NCCL_SO_PATH` 之后多卡通信行为变了**。先看启动日志：`Found nccl from environment variable VLLM_NCCL_SO_PATH=…` 说明用的是指定的库，`vLLM is using nccl==…` 给出它的实际版本；如果后一行没出现，而出现了 `Failed to load NCCL library from …`，是 `CDLL` 打不开那个文件。版本对上了、行为仍然异常，就要怀疑那个库的某个函数参数布局与 vLLM 的 21 个声明不一致，这时最直接的修法是去掉这个环境变量，回到 `torch` 钉住的那一版。

### 4. 领域库与上层：Python API 加版本约束

vLLM 用 FlashInfer 采样，契约就是一个 Python 函数签名加一个 `==` 版本：

```python title="vllm/v1/sample/ops/topk_topp_sampler.py：flashinfer_sample（v0.35.0，节选）"
def flashinfer_sample(logits, k, p, generators={}):
    """Sample from the logits using FlashInfer.

    Statistically, this function is equivalent to top-k/top-p filtering followed by
    weighted random sampling. However, this function is faster because it avoids
    sorting the logits tensor via rejection sampling.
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

- [调用](#call)依赖三件事：函数名、前三个参数的位置、`deterministic` 这个关键字。FlashInfer 0.7.6.post1 里这个函数有 18 个参数，vLLM 只用其中 4 个；FlashInfer 改了其中任何一个，vLLM 要到第一次采样时才发现；
- 文档字符串写明了数值上的约定：输出和「先过滤、再按概率抽样」只在统计上等价，不逐位相同。**领域库给上层的数值承诺，要写在调用处**；数值契约怎样分级，是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的内容。

Megatron-LM 和 TE 之间是另一种做法：Python 类继承加运行时版本探测。`megatron/core/extensions/transformer_engine.py` 里的 `TELayerNormColumnParallelLinear` 直接继承 `te.pytorch.LayerNormLinear`，`TEDotProductAttention` 继承 `te.pytorch.DotProductAttention`；`pyproject.toml` 的 `te` 可选依赖只写 `transformer-engine[pytorch,core_cu13]`，不写版本。兼容性靠代码里的探测：

```python title="megatron/core/transformer/transformer_config.py：按 TE 版本开关功能（core_v0.18.0，节选）"
if not is_te_min_version("2.14.0"):
    ...
```

`is_te_min_version` 本身只有一个比较：

```python title="megatron/core/utils.py：get_te_version 与 is_te_min_version（core_v0.18.0，节选）"
def get_te_version():
    def get_te_version_str():
        import transformer_engine as te
        if hasattr(te, "__version__"):
            return str(te.__version__)
        else:
            return version("transformer-engine")

    global _te_version
    if _te_version is None:
        # !ref te-cache
        _te_version = PkgVersion(get_te_version_str()) if HAVE_TE else PkgVersion("0.0.0")
    return _te_version

def is_te_min_version(version, check_equality=True):
    if check_equality:
        # !ref te-cmp
        return get_te_version() >= PkgVersion(version)
    return get_te_version() > PkgVersion(version)
```

节选去掉了 `packaging` 缺失时的报错和 `import transformer_engine` 的探测，把 `_te_version` 赋值的 `if / else` 合成了一行。

**例子**：环境里装的是 Megatron-LM 开发环境钉的 TE v2.16。打开 `moe_single_grouped_weight` 时，`transformer_config.py` 第 1420 行的 `is_te_min_version("2.14.0")` 把 `2.16` 和 `2.14.0` 按版本号规则比较，[`>=` 成立](#te-cmp)，检查通过；换成 TE v2.13，同一行抛 `ValueError`，信息是 `moe_single_grouped_weight and moe_single_grouped_bias require transformer-engine>=2.14.0, but your version is 2.13…`。版本号[只读一次、缓存](#te-cache)在模块级变量里，进程中途换不了。

`megatron/core` 里这样的探测一共 120 处，要求的最低版本从 0.8.0 一直到 2.14.0。**一个宽松的版本约束，要用代码里分散的版本分支来补**：Megatron-LM 能同时跑在很多个 TE 版本上，代价是每个分支都要有人测试。Megatron-LM 自己的开发环境（`[tool.uv.sources]`）把 TE 钉在 git 提交 `4220403`，正是 TE v2.16 的 tag。

### 5. 框架与引擎：精确版本加 stable ABI 审计

vLLM v0.35.0 在三个地方写了同一个 PyTorch 版本：

| 位置 | 写法 | 作用 |
|---|---|---|
| `requirements/cuda.txt` | `torch==2.14.0` | 安装时：pip 装这个版本 |
| `pyproject.toml` 的 `[build-system]` | `"torch == 2.14.0"` | 构建时：在这个版本上编译扩展 |
| `CMakeLists.txt` | `set(TORCH_SUPPORTED_VERSION_CUDA "2.14.0")` | 构建时：版本不等就打 `WARNING`（夜间版除外） |

Table: vLLM v0.35.0 写 PyTorch 版本的三个地方

精确钉版本之外，vLLM 还在 CI 里审计二进制用了哪种 ABI。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲过，CUDA 算子已经迁到只用 stable ABI 的 `_C_stable_libtorch`；`.buildkite/check-torch-abi.py` 检查 wheel 里每个 `.so`，用了不稳定的 libtorch 接口、又不在白名单上的，CI 失败：

```python title=".buildkite/check-torch-abi.py：还没迁到 stable ABI 的白名单（v0.35.0）"
# Temporary allowlist of extensions not yet on the stable ABI.
# Shrink and remove over time.
ALLOWED_UNSTABLE_LIBRARIES: tuple[str, ...] = (
    # ROCm-only legacy extensions. Most ROCm ops have moved to
    # _C_stable_libtorch, but these two modules still bind libtorch directly.
    "_C.abi3.so",
    "_rocm_C.abi3.so",
)
```

**说明**：

- 白名单只剩两项，都是 ROCm 的旧扩展。v0.28.0 时还有第三项 `third_party/deep_gemm/_C*.so`：vLLM 按上游提交把 DeepGEMM 构建进自己的 wheel，**领域库的代码由上层交付时，它的 ABI 问题也一起交给了上层**，直到它迁完才从名单里删掉；
- 脚本还会检查白名单里有没有「已经不再需要」的条目，迁移完就必须删，白名单只能缩小；
- stable ABI 让扩展不必随 PyTorch 版本重编，但 vLLM 仍然钉 `torch==2.14.0`：Python 层对 `torch` 的依赖（编译 pass、`torch.library`、Inductor 的行为）没有 ABI 那样的稳定承诺。

「不稳定的 libtorch 接口」和 stable ABI 的差别，在于 `.so` 里记下的是什么：

![普通 C++ 扩展与 stable ABI 扩展对 libtorch 的依赖](/img/in-post/anatomy-of-an-operator-abi-stacks.svg)

**说明**：

- 图里的 2.14 和 2.15 是拿两个相邻的 PyTorch 版本举例：扩展对着前一个编译，换到后一个时会怎样。vLLM v0.35.0 钉的是前一个；
- 左边的普通 C++ 扩展直接用 `at::Tensor` 的内联成员函数，编译时就按当时 `TensorImpl` 的内存布局去读字段；换一个 PyTorch 版本，只要布局变了，旧 `.so` 读到的就是错的位置，而且不报错；
- 右边的 stable ABI 扩展只调用 `aoti_torch_*` 这类 `extern "C"` 函数，`.so` 里只记函数名，布局由 libtorch 自己解释，PyTorch 承诺这组函数跨版本保留；
- `check-torch-abi.py` 用 `torch_abi_audit` 包检查 wheel 里每个 `.so` 用没用 libtorch、用的是不是 stable 的那一组。CI 失败时打印两种信息之一：`Not allowed: torch-unstable libraries outside ALLOWED_UNSTABLE_LIBRARIES: …`（新扩展用了不稳定接口，要改写成 stable API），或 `Not allowed: stale ALLOWED_UNSTABLE_LIBRARIES entries: …`（某个扩展已经迁完，要从白名单里删掉）。

### 6. 契约在什么时候被检查

把四种契约按被检查的时刻排开：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：层间契约在部署生命周期里被检查的时刻
flowchart TB
    I["<b>安装时：pip 解析依赖</b><br/>• 检查 == 与范围约束<br/>• 例：PyTorch 2.14.0 的 wheel 钉 nvidia-nccl-cu13==2.30.7"]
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

按这五个时刻，把本章出现过的症状和定位方法放在一起：

| 时刻 | 症状 | 怎么定位 | 本章的例子 |
|---|---|---|---|
| 安装时 | 装完一个包，`torch` 变了版本或变成 CPU 版 | 先 `pip install --dry-run` 看 pip 要换掉什么；再看新包对 `nvidia-*`、`torch` 写的约束 | FlashInfer 不写 NCCL 下限的原因 |
| 构建时 | CI 打印 `Not allowed: torch-unstable libraries …` | 看报出的 `.so`，查它是否还在用 `at::Tensor` 等不稳定接口 | vLLM 的 `check-torch-abi.py` |
| 加载时 | 日志出现 `Failed to load NCCL library from …`，或 pynccl 被停用 | 看 `find_nccl_library` 选的路径、`VLLM_NCCL_SO_PATH` 有没有设 | pynccl |
| 调用时 | `ValueError` / `MoEEpConfigError`，信息里写着要求的最低版本 | 信息里的版本号就是答案，对照 `pip show` 的实际版本 | `is_te_min_version`、`nccl_ep` 的下限 |
| 运行中 | 不报错，但结果不对或性能不对 | 先确认这次调用实际跑的是哪一层的代码（第三章第 2 节的日志），再拿参考实现比 | 改了 vLLM 的 RMSNorm kernel 却不生效 |

Table: 层间契约出问题时的症状与定位，按被检查的时刻排列

### 7. 小结

- 层间契约有四种：精确 wheel 版本、版本范围加运行时探测、C ABI、算子 schema 与 Python API；
- 厂商库的版本由框架用 `==` 拥有，领域库只能在运行时探测；把这个约束写错了层（领域库在安装元数据里写 NCCL 下限），pip 会把 `torch` 挤出环境；
- 直接签 C ABI 的一方自己维护签名：pynccl 的 21 个 ctypes 声明，布局写错了 ctypes 查不出来；
- 契约检查得越早越便宜；放松了的契约要用测试补上。

## 六、组织边界：正确性与性能的承诺签在哪一层

> **一个新模型带来的新算子，第一个实现为什么应该是 PyTorch 原生写法？[^q5]**

### 1. 四类团队与三条边界

算子相关的团队大致有四类：写模型的算法团队，维护框架或引擎的团队，写 kernel 的团队（可能在引擎内部，也可能是 FlashInfer、TE 这样的独立库），硬件厂商。它们之间有三条边界，每条边界交付的东西不同：

| 边界 | 交付物 | 谁验收 | 源码里的例子 |
|---|---|---|---|
| 算法团队 → 框架 / 引擎团队 | 用 PyTorch 原语写成、能跑通的模型代码；它就是数值上的定义 | 框架 / 引擎团队 | vLLM RMSNorm 的 `native` 实现<br/>SGLang `BaseFusedOp` 必须有的 `forward_native` |
| 框架 / 引擎团队 ↔ kernel 团队 | 算子 schema、参考实现、按数据类型的容忍度、固定形状集合上的性能基准 | 框架 / 引擎的测试与回归体系，自动执行 | `vllm/ir/tolerances.py` 与 `tests/kernels/ir/`<br/>`benchmarks/kernels/ir/bench_ir_ops.py` |
| 框架 ↔ 硬件厂商 | C ABI、wheel 版本、覆盖矩阵（哪些算子在哪些数据类型上可用） | 框架的 CI | PyTorch 钉 `nvidia-*` 并校验 NCCL 源码 tag |

Table: 三条组织边界与各自的交付物

**正确性与性能的承诺都签在契约这一层**：schema、参考实现、容忍度、基准形状都属于算子的契约（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)），由框架一方持有；kernel 团队交付的实现要在这份契约上自动验收，而不是在某个 kernel 的实现细节里约定。

拿 RMSNorm 的一个新 kernel 走一遍中间那条边界，数值用[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)里的玩具行：输入 `[1, 2, 3, 4]`，权重 `[1, 0.5, 1.703125, 1]`，bf16。

```mermaid
%% 图：一个 RMSNorm 新 kernel 跨过「引擎团队 ↔ kernel 团队」边界的验收过程（玩具行，bf16）
sequenceDiagram
    participant A as 算法团队
    participant E as 引擎团队（vLLM）
    participant K as kernel 团队
    participant T as 测试（tests/kernels/ir/）
    A->>E: 模型代码里的 RMSNorm（PyTorch 原语）
    Note over E: 写成 IR 算子 rms_norm 与 native 参考实现
    E->>K: 契约：schema、native、bf16 容忍度 atol 1e-3 / rtol 1.6e-2、形状集合
    K->>T: 新 provider：fp32 里连乘、舍入一次
    Note over K,T: 第三个元素：kernel 1.8671875<br/>native 1.859375，差 0.0078125<br/>允许 1e-3 + 1.6e-2 × 1.859375 = 0.03075
    T-->>K: 通过，provider 可以进优先级表
```

**说明**：

- 引擎团队交给 kernel 团队的是一份能自动执行的契约，不是一段口头描述。容忍度写在 `vllm/ir/tolerances.py`（bf16 为 atol 1e-3、rtol 1.6e-2），判定用 `torch.testing.assert_close`；
- 新 kernel 和参考实现差了 1 个 bf16 间距（1 到 2 之间相邻两个 bf16 数相差 2⁻⁷ = 0.0078125），在容忍度之内。差值出在舍入次数不同，不是 bug，这一点也是契约约定好的；
- kernel 团队不需要知道这个 RMSNorm 在哪个模型里、什么配置下被调用，引擎团队也不需要读 kernel 的实现：**边界两边只通过契约交流**。

### 2. 正确性基准：先用 PyTorch 原生实现跑通

一个新算子的第一个实现应该是 PyTorch 原语的组合，因为它一个实现同时扮演四个角色：

1. **语义定义**：之后任何 kernel「对不对」，都拿它的输出比；
2. **回退**：任何平台、任何参数都能跑，选择表的表尾永远有它；
3. **Fake 实现**：原语在 [Fake 张量](# "tip: 只有形状、dtype、设备等元数据、不分配显存也不做计算的张量。torch.compile 抓图时用它推出每个算子输出的形状。")上能跑，编译时不断图；
4. **编译器的输入**：开编译时 Inductor 能把它和前后的算子融合。

SGLang v1.0.0 把这一条写成了硬性要求。`python/sglang/kernels/README.md` 描述它的统一算子契约 `BaseFusedOp`：每个实现来源一个 `forward_<backend>` 方法（`forward_triton`、`forward_jit`、`forward_aot`、`forward_flashinfer`、`forward_deepgemm`、`forward_aiter` 等），其中 `forward_native` 标为 **required**，是「其他所有实现都要与之比对的纯 torch 正确性参考」。

有了原生实现，算子才按收益逐层下沉：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新算子从原生实现开始，按收益逐层下沉
flowchart TB
    N["<b>PyTorch 原生实现：模型代码里的原语组合</b><br/>• 语义定义<br/>• 回退<br/>• Fake 实现<br/>• 编译器的输入"]
    C["<b>框架与编译器</b><br/>• 开编译时 Inductor 把它和前后算子融成一个 kernel"]
    E["<b>引擎专属 kernel</b><br/>• 写进 csrc，由引擎的选择层选中<br/>• 随引擎两周一版发布"]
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
    C -- "编译器融合后仍不够快" --> E
    E -- "别的引擎也要、接口稳定了" --> D
    D -- "成为行业标准原语" --> V
```

**说明**：

- 每往下一步，作用范围变大、发版变慢、改动变贵；所以只在上一层确实不够时才往下走；
- 每条边上的条件只是提示，完整的判据（与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属）在[《算子的放置判据》](/operator-placement-criteria.html)；每一步要过哪些关口，在[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)；
- 下沉之后原生实现不删：它继续当语义定义和回退。

**一个完整的例子：Gemma 的 RMSNorm**。Gemma 系列模型的 RMSNorm 和 Llama 的差一点：乘的是 `1 + w` 而不是 `w`，权重初始化为全 0。它要不要一个新算子、归哪一层？vLLM v0.35.0 的写法给出了答案：

```python title="vllm/model_executor/layers/layernorm.py：GemmaRMSNorm（v0.35.0，节选）"
class GemmaRMSNorm(CustomOp):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward_native(self, x, residual=None):
        # !ref gemma-w
        weight = self.weight.float() + 1.0
        if residual is None:
            return ir.ops.rms_norm(x, weight, self.variance_epsilon)
        return ir.ops.fused_add_rms_norm(x, residual, weight, self.variance_epsilon)

    def forward_cuda(self, x, residual=None):
        # !ref gemma-cuda
        return self.forward_native(x, residual)
```

节选去掉了类型注解和文档字符串。

按本章的顺序逐条走：

1. **先问语义能不能用已有算子表达**：`x × (1 + w)` 就是权重换成 `1 + w` 的普通 RMSNorm。所以 [`forward_native` 先算出 `1 + w`](#gemma-w)，再调已有的 IR 算子 `rms_norm` / `fused_add_rms_norm`，不新增算子，也就不新增契约、不新增 kernel；
2. **[`forward_cuda` 直接调 `forward_native`](#gemma-cuda)**：不开编译时也走 IR 算子，由 `rms_norm` 的优先级表选 `vllm_c` 或 `native`；开编译时和 Llama 的 RMSNorm 一样交给 Inductor；
3. **TP > 1 时的融合也不用另写**：`AllReduceFusionPass` 里有专门的 `AllReduceFusedAddGemmaRMSNormPattern`，模式里就是 `weight.float() + 1.0`，替换成同一个 FlashInfer 融合 kernel，只是把参数 `weight_bias` 设成 1.0；
4. **结论**：Gemma 的 RMSNorm 的定义归 vLLM 的模型层（引擎专属，`layernorm.py` 由 vLLM 维护），执行跟着 `rms_norm` 走，按配置落在引擎、框架或领域库，和第三章第 2 节的 Llama 完全一样。

用玩具数核对一下等价：Gemma 的权重初始值全 0，`1 + w` 全是 1，输入 `[1, 2, 3, 4]` 得到的就是第三章第 2 节那组 `[0.36523, 0.73047, 1.09375, 1.46094]`。

反过来，假如为 Gemma 单独写一个 `gemma_rms_norm` 的 CUDA kernel 放进 `csrc`：它要有自己的 schema、参考实现、容忍度测试，要在编译 pass 里再写一套融合模式，还要在 FlashInfer 那边找对应实现，而 Llama 的 RMSNorm 上做过的每一次优化都要在它身上再做一遍。**不新增算子，就是最便宜的归属**。

### 3. 性能承诺：写在契约层，用固定基准验收

vLLM v0.35.0 的 `benchmarks/kernels/` 下有 96 个文件，`ir/bench_ir_ops.py` 是一个很好的样本。它对一个算子登记的全部实现，在同一组形状上逐个计时，再和参考实现比：

| 内容 | 脚本里的做法 |
|---|---|
| 比哪些实现 | 这个算子登记过、当前平台能用的全部 provider。H100 上的 `rms_norm` 是 `native`（PyTorch 原语，不编译时逐个调 ATen，框架层）和 `vllm_c`（vLLM 自己的 CUDA kernel，引擎专属层） |
| 形状 | token 数 {1, 2, 4, 16, 64, 256, 1024, 4096, 16384} × 隐藏维度 7 种（2048 到 16384，每个都注明来自哪个模型）× 数据类型 3 种（fp16、bf16、fp32），共 189 组 |
| 怎样计时 | 默认录成 CUDA Graph 重放 100 次取中位数，排除 CPU 启动开销 |
| 输出什么 | 每组形状各实现的微秒数和相对 `native` 的倍数；汇总几何平均、最好和最差的形状、更快和更慢的组数 |
| 记下什么环境 | GPU 型号、vLLM / PyTorch / CUDA / Triton 版本、git 提交号 |

Table: bench_ir_ops.py 比什么、怎样比（vLLM v0.35.0）

这份脚本有一份性能承诺需要的大部分内容，但它不是承诺：`.buildkite` 和 `.github` 下没有任何地方引用 `benchmarks/kernels/`，它要靠人手动跑，结果也没有阈值。把它变成一份可以验收的承诺，要补上几项：

| 项 | 内容 | 这份脚本里有没有 |
|---|---|---|
| 硬件 | 指定型号（H100 SXM）与驱动、CUDA 版本 | 一半：记下跑在什么环境，不要求是哪一种 |
| 形状集合 | 来自真实模型的形状，含 decode 的小 batch | 有：189 组 |
| 数据类型 | bf16、fp16，必要时 fp8 | 有：fp16、bf16、fp32 |
| 正确性 | 与参考实现比，用契约里按数据类型的容忍度 | 不在脚本里：由 `tests/kernels/ir/` 的 `test_impls` 用 `tolerances.py` 的 atol 1e-3、rtol 1.6e-2（bf16）去查 |
| 性能基线与阈值 | 相对参考实现或上一版本的比例，退化超过阈值即失败 | 一半：算出相对 `native` 的倍数，没有阈值，变慢也不会失败 |
| 执行方式 | 进入 CI 或定期的回归任务，结果有人签字 | 没有，手动运行 |

Table: 一份可以验收的性能承诺与 bench_ir_ops.py 的差距

还有一处差距写在脚本自己的注释里：基线用的是不编译的 `native`，而 vLLM 默认跑的是编译过的 `native`。一个新 kernel 比不编译的参考实现快 3 倍，不等于比线上在跑的那个快。

把上表各项按执行顺序串起来，就是一个新 provider 的验收流程。绿色是 vLLM 的测试和 `bench_ir_ops.py` 已经有的，橙色虚线框是它缺的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 RMSNorm 新 provider 的性能承诺验收流程，标出 vLLM 现在已有和缺少的环节
flowchart TB
    P["<b>触发：提交新 provider</b><br/>• CI 或定期回归任务自动运行<br/>• 脚本现状：手动运行"]
    H["<b>固定硬件</b><br/>• H100 SXM，驱动与 CUDA 版本写进契约<br/>• 脚本现状：只记下跑在哪块卡上"]
    C{"数值在容忍度内？"}
    B["<b>固定形状集合上计时</b><br/>• 9 种 token 数 × 7 种隐藏维度 × 3 种数据类型<br/>• 共 189 组<br/>• CUDA Graph 重放 100 次取中位数"]
    G{"有形状退化超过阈值？"}
    F1["<b>打回：数值不对</b><br/>• bf16 容忍度：atol 1e-3、rtol 1.6e-2<br/>• 报出超差的元素和差值"]
    F2["<b>打回：性能退化</b><br/>• 报出退化的形状和比例"]
    OK["<b>验收通过</b><br/>• provider 进优先级表<br/>• 本次结果成为新的基线"]
    P --> H
    H --> C
    C -- "超出" --> F1
    C -- "在范围内" --> B
    B --> G
    G -- "是" --> F2
    G -- "否" --> OK
    classDef have fill:#e8f5e9,stroke:#2e7d32
    classDef miss fill:#fff3e0,stroke:#b45309,stroke-dasharray:5 4
    class B,C have
    class P,H,G,F1,F2,OK miss
```

**说明**：

- 已经有的是中间两步：`test_impls` 按契约里的容忍度比数值，`bench_ir_ops.py` 在 189 组形状上计时。缺的是两头：谁来触发、在什么硬件上跑，以及拿结果和基线比、超阈值就打回；
- 拿第六章第 1 节的玩具行走一遍：新 kernel 第三个元素输出 1.8671875，参考实现 1.859375，差 0.0078125，小于允许的 0.03075，过了数值这一关；接着在 189 组形状上计时，任何一组比基线慢出阈值都打回。阈值取多少，由契约写明；
- 承诺写在契约层，是因为只有契约层的东西（参考实现、容忍度、形状集合）对所有实现都相同：换一个 provider，甚至换一个库，同一份承诺照样能验；
- 写在 kernel 实现里的承诺（launch 函数里「这个形状走这条分支」）没法对比、没法自动验收，也不随实现替换而保留；
- 基准怎样进入回归体系、退化怎样归因到具体实现，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

> [!NOTE] Java 经验参照：JDK、公共库、应用框架与业务代码
>
> Java 后端工程师熟悉一个相似的分层：JDK 在最下面，Guava、Netty、Apache Commons 一类公共库在上面，Spring 一类应用框架再上面，最上面是业务代码。对得上的是两条：越往下越稳定、发版越慢、越多人依赖（JDK 半年一个版本，业务代码天天发）；依赖只能向下，公共库不能引用 Spring 的类，就像 FlashInfer 的 kernel 核心不包含 PyTorch 的头文件。
>
> 对不上的也有两条。第一，JDK 是开源的，出了问题可以读源码、打补丁；算子的最下层 cuBLAS、cuDNN 是闭源二进制，只能等厂商发版。第二，Maven 遇到两个模块要同一个库的不同版本时，可以按就近原则仲裁，实在不行用 shading 改包名各带一份；Python 的原生扩展只有把源码编进自己的 wheel 才能这样做（vLLM 对 FlashAttention 就是如此），直接从 pip 装的依赖做不到，一个环境里只能有一个 `flashinfer-python`、一个 `nvidia-nccl-cu13`，vLLM v0.35.0（0.7.6.post1）和 SGLang v1.0.0（0.7.4）钉的 FlashInfer 不同，就装不进同一个环境。

### 4. 小结

- 三条组织边界交付的分别是：原生模型代码、算子契约加基准、C ABI 加 wheel 版本；
- 正确性和性能的承诺都签在契约层，由框架一方持有，用自动执行的测试与基准验收；
- 新算子从 PyTorch 原生实现开始，按收益逐层下沉，原生实现留下当语义定义和回退；能用已有算子表达的变体（Gemma 的 `1 + w`）不新增算子。

## 七、本文小结

1. **四层按作用范围划分**：硬件厂商库（一种硬件上的全部软件）、独立领域库（多个框架与引擎）、框架与编译器（一个框架上的全部模型）、引擎专属（一个引擎）。分层看维护者、发版单位与作用范围，不看技术栈。
2. **依赖只指向作用范围更大的层**：FlashInfer 的 kernel 核心通过 TVM FFI 导出、不包含任何 PyTorch 头文件，TE 的核心是 `extern "C"` 的 `nvte_*` 函数，框架只出现在薄薄的 Python 绑定里。
3. **工具链与分层正交**：每层都用 CUTLASS，版本从 2025-09 的提交到 v4.7.1 各不相同；编译期消费的工具链可以各钉各的，Triton、CuTe DSL 这类运行期消费的工具链一个环境只能有一个版本。谁维护定义决定层，谁生成代码只是工具链。
4. **归属要按调用点和配置说**：给一次调用定层，问实际代码在哪个 wheel、谁维护、几个使用方。H100、TP=2、默认 `-O2` 时，若融合 pass 启用且编译区间上界不超过融合上限，匹配的 RMSNorm 和前面的 all-reduce 一起被换成 FlashInfer 的融合 kernel；未融合时，RMSNorm 由 Inductor 生成；`--enforce-eager` 时是 vLLM 自己的 kernel。认错了层，改的代码不生效，报的问题找错团队。
5. **发版越往下越慢**：NCCL 约 14 周、PyTorch 约 8 周、TE 约 4 周、两个引擎 2 周出头、FlashInfer 约 1.5 周。下层版本到引擎的延迟是沿途钉版本延迟之和，NCCL 2.30.7 发布 149 天后才第一次进 vLLM，到 v0.35.0 时已发布 186 天。
6. **层间契约有四种形式**：精确的 wheel 版本、版本范围加运行时探测、C ABI、算子 schema 与 Python API。厂商库版本由框架用 `==` 拥有，领域库只能在运行时探测；把 NCCL 下限写进 FlashInfer 的安装依赖，pip 会把 `torch` 换成 CPU 版。契约越松越要靠测试补。
7. **承诺签在契约层**：正确性基准是 PyTorch 原生实现，性能承诺是契约层上固定硬件、固定形状、带阈值、自动执行的基准；vLLM 的 `bench_ir_ops.py` 有形状集合和各实现的对比，但没有阈值、不进 CI，还不是承诺。

**落地顺序**：

1. 遇到一个算子的问题，先定层：用 `VLLM_LOGGING_LEVEL=DEBUG` 的日志（`Replaced N patterns`、`Selected implementations: …`）确认这次调用实际跑的是哪个包的代码；
2. 修复写在出错的那一层，按第四章第 3 节的表估算多久能到用户手里；等不及就在离用户最近的一层止血（关掉对应的 pass 或换 provider）；
3. 新增一个算子前，先看语义能不能用已有算子表达；不能，就从 PyTorch 原生实现开始，按收益逐层下沉；
4. 给下层的依赖写约束时，只约束自己拥有的那一层：厂商库的版本留给框架，自己需要的下限在运行时检查。

## 八、自测

1. vLLM v0.35.0、两块 H100、TP=2、默认配置下做 decode，`post_attention_layernorm` 这次 RMSNorm 实际由哪一层的代码执行？改成 `--enforce-eager` 呢？

   <details markdown="1"><summary>答案</summary>
   编译时若 `AllReduceFusionPass` 已启用，且编译区间上界不超过融合上限，匹配的 o_proj 后 all-reduce 与带残差 RMSNorm 一起换成 FlashInfer 的 `allreduce_fusion`（独立领域库）；否则 RMSNorm 由 Inductor 生成。`--enforce-eager` 时不编译，这个 pass 不存在，all-reduce 走 vLLM 的 custom all-reduce，RMSNorm 由 `vllm_c` provider 调 `torch.ops._C.fused_add_rms_norm`，都在引擎专属层。
   </details>

2. 同样的模型改用 TP=8，batch 128 的 decode 步里，all-reduce 后面那次 RMSNorm 由谁执行？为什么和 batch 64 不同？

   <details markdown="1"><summary>答案</summary>
   由 Inductor 生成的 Triton kernel 执行（框架与编译器层），all-reduce 由 vLLM 的通信层另外按大小选实现。H100 上 TP=8 的融合上限是 0.5 MiB，每个 token 的隐藏状态 4096 × 2 字节 = 8 KiB，上限折合 64 个 token；batch 128 超过上限，落在另一个编译区间，那个区间的图不做融合替换。batch 64 正好等于上限，仍然融合。
   </details>

3. vLLM v0.35.0 默认装上的 NCCL 是哪个版本？它经过了哪几次钉版本？

   <details markdown="1"><summary>答案</summary>
   2.30.7（tag 在 2026-06-04）。PyTorch 2.14.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.30.7` 钉住它（08-26，相隔 83 天）；vLLM 从 v0.33.0（10-31，再隔 66 天）起用 `torch==2.14.0` 钉住这个 PyTorch，v0.35.0（12-07）没有换。vLLM v0.35.0 发版时这个 NCCL 已经发布 186 天。
   </details>

4. FlashInfer 的 MoE 专家并行后端 `nccl_ep` 在 Blackwell 上要求 NCCL ≥ 2.30.7，为什么它不在 `requirements.txt` 里写 `nvidia-nccl-cu13>=2.30.7`？

   <details markdown="1"><summary>答案</summary>
   因为 `torch` 的 CUDA 13 wheel 把 NCCL 钉成精确版本（PyTorch 2.13.0 是 `==2.29.7`），再加一个 `>=2.30.7` 的下限会让依赖无解，pip 会去换 `torch` 的版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限放到运行时检查。
   </details>

5. 一个 vLLM 进程里，vLLM 的扩展按 CUTLASS v4.7.1 编译，FlashInfer 按 CUTLASS 的另一个提交编译，会冲突吗？两者若要求不同版本的 `nvidia-cutlass-dsl` 呢？

   <details markdown="1"><summary>答案</summary>
   CUTLASS 不冲突：它是只有头文件的模板库，在各自的编译单元里展开、编进各自的 `.so`，运行时没有一个需要加载的「CUTLASS 库」。`nvidia-cutlass-dsl` 会冲突：它是运行时生成 kernel 的 Python 包，一个环境只能装一个版本，所以 vLLM v0.35.0 与 SGLang v1.0.0 都钉 4.8.0。
   </details>

6. Megatron-LM 的 `swiglu` 最终跑的是 Inductor 生成的 Triton kernel，它属于框架与编译器层吗？

   <details markdown="1"><summary>答案</summary>
   不属于，它属于引擎专属层。函数定义在 `megatron/core/fusions/fused_bias_swiglu.py`，由 Megatron-LM 维护、随 Megatron-LM 发版；`@jit_fuser` 在 PyTorch ≥ 2.2 时等于 `torch.compile`，只决定代码由谁生成。层由谁维护定义决定，生成方式属于与分层正交的工具链。
   </details>

7. vLLM v0.35.0 的 `bench_ir_ops.py` 把 RMSNorm 的各个实现放在 189 组形状上计时，算出相对参考实现的倍数。要让它成为 kernel 团队对框架团队的性能承诺，至少还缺哪三项？

   <details markdown="1"><summary>答案</summary>
   缺指定的硬件（现在只记录跑在什么环境）、退化阈值（现在变慢了也不会失败）、自动执行（`.buildkite` 与 `.github` 都不引用它，要手动跑）。另外它的基线是不编译的 `native`，线上默认跑的是编译过的，应当拿后者当基线。
   </details>

8. vLLM 的 KV 写入 `reshape_and_cache_flash` 收到一个 token 的 `slot_mapping` 值 115，`block_size` 为 16，它写到哪一块的第几行？这个 kernel 为什么留在引擎专属层，而不交给 FlashInfer 的 `append_paged_kv_cache`？

   <details markdown="1"><summary>答案</summary>
   块号 115 / 16 = 7，块内偏移 115 % 16 = 3，写到第 7 块的第 3 行（slot 为 −1 的补齐 token 直接跳过）。它的接口由 vLLM 调度器每一步算出的 `slot_mapping` 决定，格式随 vLLM 的 KV 管理一起变；FlashInfer 的函数要的是 `batch_indices`、`positions`、`kv_indices`、`kv_indptr`、`kv_last_page_len` 这一套自己的元数据。放进 FlashInfer，vLLM 每改一次 KV 布局都要等 FlashInfer 发版再改钉版本，1 到 5 周。
   </details>

9. 一个 kernel 团队在 vLLM v0.35.0 的 `csrc` 里把 `fused_add_rms_norm` 优化快了一倍，用两块 H100、TP=2、默认配置、batch 64 测端到端性能，数字没变。为什么？怎么确认、怎么测到自己的 kernel？

   <details markdown="1"><summary>答案</summary>
   这个配置下有 64 处带残差和 1 处无残差的潜在匹配点。pass 启用且 batch 64 所在编译区间的上界不超过融合上限时，匹配到的节点走 FlashInfer，未匹配的 RMSNorm 仍由 Inductor 生成。用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，日志里有 `Flashinfer max size: 64 MB, Maximal number of tokens used by Flashinfer Allreduce Fusion: 8192` 和 `Replaced N patterns`。要测自己的 kernel，加 `--enforce-eager`（不编译，走 `vllm_c` provider），只用 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'` 关掉这个 pass 不够：编译还开着，RMSNorm 由 Inductor 生成，仍然测不到 `csrc` 里的 kernel。
   </details>

[^q0]: 四层，按作用范围从大到小：硬件厂商库（cuBLAS、cuDNN、NCCL，NVIDIA 维护，NCCL 约 14 周一个小版本，二进制交付）；独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE，领域团队或社区维护，FlashInfer 约 1.5 周、TE 约 4 周一版，自己的 wheel 或被上层按 commit 编进二进制）；框架与编译器（PyTorch 的 ATen、SDPA、FlexAttention、Inductor，PyTorch 团队维护，约 8 周一版）；引擎专属（vLLM 的 `csrc`、SGLang 的 `sglang-kernel`、Megatron-LM 的 `fusions`，随引擎 2 周出头一版）。写 kernel 的工具链（CUTLASS、Triton、CuTe DSL）与分层正交。依赖只指向作用范围更大的层。契约按边界签成不同形式：厂商库与框架之间是 C ABI 加精确的 wheel 版本（PyTorch 2.14.0 钉 `nvidia-nccl-cu13==2.30.7`）；领域库与上层之间是 Python API 加版本约束（vLLM 钉 `flashinfer-python==0.7.6.post1`，Megatron-LM 用 120 处 `is_te_min_version` 探测）；框架与引擎之间是精确的 `torch==` 加算子 schema 与 stable ABI 审计。正确性与性能的承诺签在算子契约这一层。详见[第二章](#二四层与正交的工具链)、[第四章](#四各层的维护者与发版节奏)、[第五章](#五层间的契约签成什么形式)。

[^q1]: 推理表（vLLM v0.35.0，H100，默认 `-O2`，TP=2，融合 pass 已启用且编译区间上界不超过融合上限）：投影的 cuBLAS、logits 汇集的 NCCL 属厂商库（NVIDIA）；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；嵌入的 ATen kernel、Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 与 all-reduce 都换成 vLLM 自己的 kernel；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、attention、激活、损失、优化器都在框架层，投影与通信在厂商层；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，`swiglu` 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。详见[第三章](#三逐算子归属一步-decode-与一步训练)。

[^q2]: 写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收。不写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.35.0 的 `bench_ir_ops.py` 已有各实现的对比和 189 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。详见[第六章](#六组织边界正确性与性能的承诺签在哪一层)。

[^q3]: NCCL 2.30.7，tag 在 2026-06-04。它经过两次钉版本才到 vLLM：PyTorch 2.14.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.30.7` 钉住它（2026-08-26，隔 83 天），vLLM v0.33.0 第一次用 `torch==2.14.0` 钉住这个 PyTorch（2026-10-31，再隔 66 天），v0.35.0（2026-12-07）仍是这一版。v0.35.0 发版时它已发布 186 天，其间 NCCL 又发了 2.31.2、2.32.3、2.32.6、2.32.7。想绕过这条链，可以用 `VLLM_NCCL_SO_PATH` 让 vLLM 的 pynccl 加载别的 `libnccl.so`，兼容性由部署者负责。详见[第四章](#四各层的维护者与发版节奏)。

[^q4]: 因为 `torch` 的 CUDA 13 wheel 已经把 NCCL 钉成精确版本（PyTorch 2.13.0 是 `==2.29.7`），FlashInfer 再写 `>=2.30.7` 会让依赖无解，pip 会改装别的 `torch` 版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限检查放到运行时（`flashinfer/moe_ep/core/validation/common.py`）：只在 `nccl_ep` 后端、compute capability ≥ 10.0 时比较，低于 2.30.7 抛 `MoEEpConfigError`，并提示用 `pip install --no-deps` 单独升级 NCCL。在装了 `torch` 的环境里，厂商库的版本由框架这一层拥有，领域库只能在运行时探测。详见[第五章第 2 节](#2-厂商库与框架精确的-wheel-版本)。

[^q5]: 因为 PyTorch 原生实现一份代码同时承担四个角色：语义定义（之后任何 kernel 都拿它的输出比对）、回退（任何平台、任何参数都能跑）、Fake 实现（编译时不断图）、编译器的输入（开编译时 Inductor 能把它和前后算子融合）。SGLang v1.0.0 的 `BaseFusedOp` 把 `forward_native` 标为必须实现的正确性参考，vLLM 的 `CustomOp` 同样以 `forward_native` 打底。之后按收益逐层下沉：编译器融合后仍不够快，才写引擎 kernel，别的引擎也要、接口稳定了才进领域库；下沉后原生实现不删。详见[第六章第 2 节](#2-正确性基准先用-pytorch-原生实现跑通)。
