---
layout: post
series: operator-engineering
title: "算子工程（04）：算子库的分层与归属"
subtitle: "Layering and Ownership of Operator Libraries: Vendor, Domain, Framework and Engine"
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, FlashInfer, Architecture, AI-Infra]
catalog: true
date: 2026-09-05
---

> **更新 @2027-01-02**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布），版本号、发版日期与钉版本关系也取到这一天；对照的 SGLang 是 v1.0.1（2026-12-22 发布），FlashInfer 是 v0.35.0 钉的 0.7.6.post1；训练侧是 torchtitan v0.5.0、Megatron-LM core_v0.21.0 与 Transformer Engine v2.22.0。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)把一步训练和一步推理的两张来源表逐行对齐，回答了训练和推理的算子在哪里共享、在哪里分叉。这一篇换一个角度看同样的两张表：每一格的算子由哪个库提供，那个库归谁维护、多久发一次版，上层又通过什么接口用它。

例子贯穿全篇：vLLM v0.35.0 在两块 H100 上以 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重按列或按行切到多块卡上，按行切分的线性层算完要做一次 all-reduce，把各卡的部分和加起来。")=2 服务 Llama 3 8B（bf16，其余全用默认配置），跑一步 decode。这一步里：

- 五个投影（QKV、O、gate_up、down、lm_head）经 `F.linear` 调 [cuBLAS](# "tip: CUDA Basic Linear Algebra Subroutines，NVIDIA 的稠密线性代数库，随 CUDA 工具包发布，闭源。cuBLASLt 是它的轻量接口，支持更多融合与数据类型。")；
- attention 来自 vLLM 组织维护的 FlashAttention 分支，KV 写入来自 vLLM 自己的 CUDA kernel；
- RoPE 和 SiluAndMul 由 PyTorch 的编译器 Inductor 现场生成 Triton kernel；
- 每次 all-reduce 连同它后面的加残差和 RMSNorm，被换成 FlashInfer 的一个融合 kernel；采样也交给 FlashInfer；
- logits 在两张卡之间做 all-gather，走 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的集合通信库，提供 all-reduce、all-gather 等多卡通信原语，开源。")。

这些库分属四个维护方，发版间隔从一周多到三个多月不等。本文的核心问题是：

> **算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？[^q0] 一步训练与一步推理两张来源表里的每一格，分别属于哪一层、由谁维护？[^q1] 框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？[^q2]**

## 一、总览

本文分三步：

1. **先立层**（第二章）：用「一个库服务多少使用方」把算子库分成四层，再看写 kernel 的语言和这四层是什么关系；
2. **再归位**（第三章）：拿一步 decode 和一步训练，逐个算子看它落在哪一层。同一个算子换个配置就换了层；
3. **再看层与层之间**（第四到六章）：各层多久发一次版、靠什么接口对接、正确性和性能由谁承诺。

本文只回答算子**现在在哪一层**。一个新算子**该放进哪一层**，看[《算子的放置判据》](/operator-placement-criteria.html)；位置变了**怎样搬过去**，看[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先立层，再归位，再看层间的节奏与契约
flowchart TB
    subgraph GL["立层与归位（第二、三章）"]
        direction TB
        C2["<b>四层与正交的工具链（第二章）</b><br/>• 按作用范围分四层：厂商库、领域库、框架、引擎<br/>• 依赖只指向作用范围更大的层<br/>• CUTLASS、Triton 是与分层正交的工具链<br/>• 每一层该同时维护几种 kernel 语言"]
        C3["<b>逐算子归属（第三章）</b><br/>• 一层 decoder 的十个步骤分属四层<br/>• 同一个 RMSNorm 随配置落在三层；认错层，改了代码不生效<br/>• torchtitan 与 Megatron-LM 的两种分层"]
        C2 -- "用四层给真实算子归位" --> C3
    end
    subgraph GB["层与层的关系（第四、五章）"]
        direction TB
        C4["<b>维护者与发版节奏（第四章）</b><br/>• 用 tag 日期算发版间隔：从 14 周到 2 周<br/>• NCCL 经两次钉版本，到 vLLM v0.35.0 时已发布 186 天<br/>• 一处改动最晚多久到用户：引擎 23 天，厂商库 309 天"]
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

- **立层 ① 四层与正交的工具链**：按作用范围分四层，依赖只指向作用范围更大的层；CUTLASS、Triton 是与分层正交的工具链，每一层以哪种 kernel 语言为主也在这里讲（[第二章](#二四层与正交的工具链)）。
- **立层 ② 逐算子归属**：拿一步 decode 和一步训练逐个算子归位，同一个 RMSNorm 随配置落在三层（[第三章](#三逐算子归属一步-decode-与一步训练)）。
- **层间 ① 维护者与发版节奏**：用各库的 tag 日期算发版间隔，看下层的版本怎样沿依赖传到引擎（[第四章](#四各层的维护者与发版节奏)）。
- **层间 ② 层间契约**：节奏不同的库靠 wheel 版本、运行时探测、C ABI、Python API 四种契约对接，分别在安装、构建、加载、调用时被检查（[第五章](#五层间的契约签成什么形式)）。
- **组织边界**：算法、框架、kernel 团队与硬件厂商之间，正确性与性能的承诺写在哪一层、由谁验收（[第六章](#六组织边界正确性与性能的承诺签在哪一层)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 四层与正交的工具链 | 按作用范围分四层，定层的三个问题<br/>依赖只指向作用范围更大的层<br/>工具链是正交的一维<br/>一个库该同时维护几种 kernel 语言 |
| 三 | 逐算子归属 | 一步 decode 的算子来源<br/>同一个 RMSNorm 落在三层，认错层的排查<br/>一步训练的两种分层 |
| 四 | 维护者与发版节奏 | 用 tag 日期算发版间隔<br/>下层的版本经上层钉版本才到达引擎<br/>节奏差决定改动要等多久，修复与止血写在哪层 |
| 五 | 层间的契约 | 四种契约形式<br/>厂商库与框架：精确的 wheel 版本<br/>引擎直接签 C ABI：pynccl<br/>领域库与上层：Python API 加版本约束<br/>框架与引擎：精确版本加 stable ABI 审计<br/>契约在什么时候被检查 |
| 六 | 组织边界 | 四类团队与三条边界，一次交付怎样验收<br/>正确性基准：先用 PyTorch 原生实现跑通；Gemma RMSNorm 的归属<br/>性能承诺：写在契约层，用固定基准验收 |
| 七 | 本文小结 |  |
| 八 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、四层与正交的工具链

### 1. 按作用范围分四层

分层看的不是算子算什么，也不是代码编在哪个包里，而是两件事：kernel 的接口由谁定义，给多大范围用。它随哪个包交付，决定的是修复怎样到用户手里。

#### 三个词：发版单位、维护者、作用范围

- **发版单位**：用户一次安装拿到的那个包。Python 生态里是一个 [wheel](# "tip: Python 的二进制安装包，扩展名 .whl，本质是一个 zip：里面有 .py 文件、编好的 .so 文件，以及一个 METADATA 文件，用 Requires-Dist 行声明它依赖哪些包、什么版本。pip install 装的就是它。")：`pip install vllm==0.35.0` 拿到的 `vllm` wheel 里既有 Python 代码，也有编好的 CUDA 扩展 `.so`，它们一起发版、一起升级；
- **维护者**：有权改这份代码、决定什么时候发版的团队；
- **作用范围**：一个库里的算子服务多少使用方。cuBLAS 的矩阵乘服务所有在 NVIDIA GPU 上做线性代数的软件；vLLM 的 KV 写入 kernel 只服务 vLLM。

**钉版本**指在依赖声明里用 `==` 写死上游的版本号，例如 vLLM v0.35.0 的 `requirements/cuda.txt` 写 `torch==2.14.0`：pip 只会装这一个版本，上游发了新版也不会自动用上。

#### 四层各有哪些库

四层按作用范围从大到小排：

| 层 | 作用范围 | 代表库与版本 | 维护者 | 交付形式 |
|---|---|---|---|---|
| 硬件厂商库 | 一种硬件上的全部软件 | cuBLAS / cuBLASLt（CUDA 13.0.3 工具包）<br/>cuDNN 9.24.0.43<br/>NCCL 2.30.7 | 硬件厂商（这里是 NVIDIA） | 二进制；pip 上是 `nvidia-*`、`cuda-toolkit` 这类 wheel。cuBLAS、cuDNN 闭源，NCCL 开源 |
| 独立领域库 | 多个框架、多个引擎 | FlashInfer 0.7.6.post1<br/>FlashAttention（含 vLLM 的分支）<br/>DeepGEMM<br/>Transformer Engine（TE）v2.22.0 | 领域团队或社区：FlashInfer 团队、Dao-AILab、DeepSeek、NVIDIA 的 TE 团队 | 自己的 wheel（可带 JIT 编译），或被上层按 commit 拉源码编进自己的二进制 |
| 框架与编译器 | 一个框架上的全部模型 | PyTorch：ATen、SDPA、FlexAttention、Inductor | PyTorch 团队 | `torch` wheel；Inductor 生成的 kernel 在用户机器上现场编译 |
| 引擎专属 | 一个引擎 | vLLM 的 `csrc`（`_C`、`_C_cache_ops`、`_C_custom_ar`）<br/>SGLang 的 `sglang-kernel` 0.4.12<br/>Megatron-LM 的 `megatron/core/fusions/` | 各引擎的维护者 | 随引擎的 wheel 发布 |

Table: 算子库的四层（厂商库版本取 PyTorch 2.14.0 的 CUDA 13.0 wheel 所钉的版本）

表里厂商库的三个版本，是 vLLM v0.35.0 钉住的 PyTorch 2.14.0、按 CUDA 13.0 构建的 wheel 声明的依赖（SGLang v1.0.1 钉的是下一个小版本 2.15.0），第五章第 2 节会看到它们写在哪里。

![四层算子库与正交的工具链（vLLM v0.35.0、SGLang v1.0.1、Megatron-LM core_v0.21.0 一侧的真实版本）](/img/in-post/operator-library-layering-and-ownership-four-layers.svg)

**说明**：

- 四条横带是四层，越往下作用范围越大。每个方框是一个真实的库，写的是本系列锚点钉住的版本；
- 右侧竖栏是写 kernel 用的工具链，按横带对齐：每一层都在用 CUTLASS，用的却不是同一个版本（本章第 3 节）；
- 引擎专属一层里，SGLang 的 `sglang-kernel` 放在 SGLang 仓库的 `python/sglang/kernels/aot` 目录下，却是一个单独发版的 wheel（版本 0.4.12，作者写的是「SGLang Kernel Team」）。它仍然只服务 SGLang，作用范围决定它属于引擎专属，而不是独立领域库。

**分层的依据是 kernel 和它的接口由谁定义、给多大范围用，不是技术栈**。一个库用不用 CUTLASS、是不是开源、是 C++ 还是 Python，都不改变它在哪一层。

#### 给一次调用定层：依次问三个问题

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：给一次算子调用定层的三个问题
flowchart TB
    Q0["<b>一次具体的算子调用</b><br/>• 模型、硬件、并行度、编译选项都已确定"]
    Q1["<b>① 实际执行的是哪个 kernel，它的接口由谁定义</b><br/>• 看调用它的那个函数是谁写的，不看它编在哪个包里"]
    Q3{"② 这个接口给多大范围用"}
    Q2["<b>③ 它在哪个 wheel 里</b><br/>• 不改变层<br/>• 决定跟谁一起发版、修好了走哪条路到用户"]
    V["<b>硬件厂商库</b><br/>• 一种硬件上的全部软件"]
    D["<b>独立领域库</b><br/>• 多个框架、多个引擎"]
    F["<b>框架与编译器</b><br/>• 一个框架上的全部模型"]
    E["<b>引擎专属</b><br/>• 只有一个引擎"]
    Q0 --> Q1 --> Q3
    Q3 -- "整个硬件生态" --> V
    Q3 -- "几个框架和引擎" --> D
    Q3 -- "一个框架" --> F
    Q3 -- "一个引擎" --> E
    V & D & F & E --> Q2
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

- 第 ① 问的对象是「这一次调用实际跑的代码」，不是算子的名字。同一个 RMSNorm 换一个配置，跑的就是另一家的 kernel（第三章第 2 节）；
- 第 ② 问还决定接口能不能随便改：使用方越多，改一次接口牵动的人越多；
- 第 ③ 问单独放在最后，因为领域库的代码常常编进上层的 wheel：vLLM 的 wheel 里就有 FlashAttention 和 DeepGEMM。它们照样按 `flash_attn_varlen_func`、`fp8_gemm_nt` 这些领域库自己的接口调用，仍属领域库；变的只是交付，要随 vLLM 发版（本章第 2 节）。

#### 六次真实调用各在哪一层

| 调用 | ① 接口由谁定义 | ② 给多大范围用 | 层 | ③ 所在的 wheel |
|---|---|---|---|---|
| KV 写入 `reshape_and_cache_flash` | vLLM | 只有 vLLM：它按 vLLM 的 `slot_mapping` 寻址 | 引擎专属 | `vllm`（扩展模块 `_C_cache_ops`） |
| decode attention `flash_attn_varlen_func` | FlashAttention（上游 Dao-AILab，vLLM 用自己组织的分支） | 多个框架和引擎 | 独立领域库 | `vllm`（源码按提交编进来） |
| 采样 `top_k_top_p_sampling_from_logits` | FlashInfer 团队 | vLLM、SGLang 等多个引擎 | 独立领域库 | `flashinfer-python` |
| 投影 `F.linear` 里的矩阵乘 | NVIDIA（cuBLAS） | 所有用 CUDA 做线性代数的软件 | 硬件厂商库 | `cuda-toolkit` 的 `cublas` 部分 |
| Megatron-LM 的 `swiglu` | Megatron-LM | 只有 Megatron-LM | 引擎专属（用什么工具写都不变，本章第 3 节） | `megatron-core` |
| SDPA 的 FlashAttention 后端 | PyTorch：入口是 ATen 的 `_flash_attention_forward`，里面用上游的 kernel 源码 | 一个框架上的全部模型 | 框架与编译器 | `torch`（上游源码按提交编进来） |

Table: 六个算子调用按三个问题定层

**说明**：

- KV 写入和采样都是引擎每步必调的 kernel，差别在第 ② 问：采样的参数是 logits、k、p，谁都造得出来；KV 写入的 `slot_mapping` 只有 vLLM 的调度器算得出来，别的引擎拿到这个 kernel 也用不了。**一个算子的接口由谁的私有数据结构决定，它就归谁**。`slot_mapping` 怎样寻址、为什么不能改用 FlashInfer 的写入函数，见[《算子的放置判据》的「与引擎私有状态的耦合」](/operator-placement-criteria.html#1-与引擎私有状态的耦合)；
- 第二行和最后一行用的都是 FlashAttention 的 kernel 源码，层却不同。vLLM 照 FlashAttention 的接口直接调，换成上游的包，调用不用改；PyTorch 在 ATen 里自己写了一层入口（`aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp`），别的库用不到它，它就是框架的一个算子。两处 kernel 本身算错了，都要找写它的一方修（本章第 2 节）。

### 2. 依赖只指向作用范围更大的层

#### 依赖的两种形式与方向

「A 依赖 B」在这里有两种具体形式：

- **写在安装元数据里**：A 的 wheel 声明了 B，pip 安装 A 时会装 B；
- **写在代码里**：A 在 import、加载或编译时用到 B 的函数、头文件、`.so`。

两种都意味着 B 改了接口，A 可能要跟着改。

四层之间的依赖有一个方向：**作用范围小的依赖作用范围大的，反过来不行**。厂商库不知道 PyTorch 的存在；框架不依赖任何引擎；引擎可以越过中间两层直接用厂商库（第五章第 3 节的 pynccl 就是这样）。

#### FlashInfer 与 PyTorch 互相引用，方向为什么仍然一致

领域库与框架之间看起来有双向的依赖：

- FlashInfer 的 `requirements.txt` 列了 `torch`，它的 Python 函数接受 `torch.Tensor`；
- PyTorch 反过来把上游 FlashAttention 作为 `third_party/flash-attention` 子模块，在 `aten/src/ATen/CMakeLists.txt` 里把它的 `.cu` 文件编进 ATen。

后一条是框架用领域库，方向没有问题。前一条要看 FlashInfer 的 **kernel 核心**有没有用到 PyTorch。它导出函数的方式是这样的：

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

- FlashInfer 的 C++ / CUDA 代码通过 [TVM FFI](# "tip: Apache TVM 项目拆出来的一套跨语言调用接口（apache-tvm-ffi 包）：用 C 风格的函数签名和 DLPack 张量视图在 C++ 与 Python 之间传递张量，不依赖任何深度学习框架的 C++ 类型。") [导出函数](#tvm-export)，参数是 `TensorView`，不是 PyTorch 的 `at::Tensor`。几千个源文件里，包含 PyTorch 头文件的只有两个；
- 除了这两个文件，FlashInfer 编出来的 `.so` 不链接 libtorch，`requirements.txt` 里的 `torch` 也不写版本：kernel 核心不依赖框架，只有 Python 这一层薄薄的绑定把 `torch.Tensor` 转成张量视图；
- TE 是同一个结构：核心库只导出 `nvte_rmsnorm_fwd` 这样的 C 函数，PyTorch 和 JAX 各有一层薄薄的绑定去调它。

方向反过来会怎样？假如 FlashInfer 的 kernel 核心直接用 PyTorch 的 C++ 接口：

- 编出的 `.so` 只能配编译时用的那个 `torch`（这套 C++ 接口不承诺跨版本兼容，第五章第 5 节）；
- 于是每个 FlashInfer 版本，要为每个 `torch` 版本各发一个包。vLLM 钉 2.14.0，SGLang 钉 2.15.0，拿到的是两份不同的二进制；
- 「被多个引擎共用」就只剩源码层面的共用了。

#### 一个 vLLM 环境里各包的依赖

![一个 vLLM v0.35.0 环境里各包的依赖，按四层排开](/img/in-post/operator-library-layering-and-ownership-deps.svg)

**说明**：

- 实线是写进 wheel 元数据的依赖：vLLM 用 `==` 钉住 `torch` 和 `flashinfer-python`，`torch` 用 `==` 把三个厂商库钉到补丁号。它们都从作用范围小的层指向作用范围大的层；
- 唯一向上的箭头是 FlashInfer 的 Python 绑定指向 `torch`，而且是虚线、不写版本：它只用 `torch.Tensor` 这个类型，kernel 核心本身不认识 PyTorch。所以同一个 FlashInfer wheel 能装进 vLLM 的 `torch` 2.14.0 环境，也能装进 SGLang 的 2.15.0 环境；
- 右边那条虚线是 vLLM 的 pynccl 越过框架和领域库，直接加载厂商库的 `libnccl.so.2`（第五章第 3 节）。

#### 代码属于领域库、交付属于上层

领域库的代码也可以不走自己的 wheel，由上层编进自己的包：

- PyTorch 按提交钉住上游的 FlashAttention 源码，编进自己的 `torch` 包，不维护分支。修 bug 要等上游修好，PyTorch 再改钉的提交；
- vLLM 也把 FlashAttention 编进自己的包，但维护着自己的分支 `vllm-project/flash-attention`，可以自己改。

wheel 不改变层，只改变修 bug 的路。两种做法的取舍见[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。

### 3. 工具链是正交的一维

CUTLASS、Triton、CuTe DSL 这类东西本身不放任何算子，它们是写 kernel 的工具，任何一层都可以用。

#### 每层都用，各钉各的版本

| 库（层） | CUTLASS | Triton 与 Python DSL |
|---|---|---|
| vLLM v0.35.0（引擎专属） | v4.7.1（`CMakeLists.txt` 的 `CUTLASS_REVISION`） | 运行用 `torch` 带来的 Triton；`triton_kernels` 取自 Triton v3.5.1 源码；`nvidia-cutlass-dsl[cu13]==4.8.0` |
| `sglang-kernel` 0.4.12（引擎专属） | `57e3cfb`（2025-09-16 的提交） | `nvidia-cutlass-dsl[cu13]==4.8.0`（SGLang 的 `pyproject.toml`） |
| PyTorch 2.14.0（框架与编译器） | v4.6.1（`third_party/cutlass`） | Triton 3.8.0（`.ci/docker/triton_version.txt`） |
| FlashInfer 0.7.6.post1（独立领域库） | `b46b16d`（2026-04-21 的提交） | `nvidia-cutlass-dsl>=4.8.0` |
| TE v2.22.0（独立领域库） | `cdcf8d8`（2026-08-26 的提交） | `common/triton/` 下的几个 Triton kernel，用环境里已有的 Triton |

Table: 各库钉住的 kernel 工具链版本

#### 编译期消费的可以并存，运行期消费的只能有一个

一个 vLLM v0.35.0 进程里，同时装着按 CUTLASS v4.7.1 编的 vLLM 扩展和按另一个 CUTLASS 提交编的 FlashInfer kernel，这不冲突，而 `nvidia-cutlass-dsl` 却必须统一。差别在工具链被消费的方式：

- **编译期消费的工具链可以各钉各的**：CUTLASS 是只有头文件的 C++ 模板库，模板在各库自己的编译单元里展开，编进各自的 `.so`，运行时不存在一个「CUTLASS 库」需要加载；
- **运行期消费的工具链一个环境只能有一个版本**：Triton 和 [CuTe DSL](# "tip: NVIDIA 在 CUTLASS 4 里推出的 Python 写 kernel 的方式，pip 包名 nvidia-cutlass-dsl：用 Python 描述分块与数据搬运，运行时生成并编译成 GPU 代码。") 是 Python 包，kernel 在用户机器上由它们现场生成和编译。同一个环境只能装一个 `triton`、一个 `nvidia-cutlass-dsl`，所以 vLLM v0.35.0 与 SGLang v1.0.1 都钉 `nvidia-cutlass-dsl[cu13]==4.8.0`，Triton 的版本则由 `torch` 决定。

两种消费方式的差别，在 kernel 的机器码什么时候生成：

- **CUTLASS 在构建时用完**。它的 GEMM 形如 `template <typename T, int TileM> struct Gemm { … };`，类型和块大小都是空着的模板参数。vLLM 的源码里写下 `Gemm<bfloat16, 128>`，编译器就按这组参数生成一份具体代码，编进 vLLM 的 `.so`；FlashInfer 用自己钉的那份模板，编进自己的 `.so`。编完之后不再需要 CUTLASS，两边版本不同也不冲突；
- **Triton 在用户机器上才用到**。`@triton.jit` 的函数第一次被调用时，才由当前环境里那一个 `triton` 包编译成 GPU 代码。换一个 `triton` 版本，生成的代码就可能不同。

![编译期消费与运行期消费的工具链在一个 vLLM v0.35.0 环境里的位置](/img/in-post/operator-library-layering-and-ownership-toolchain.svg)

**说明**：

- 左边是编译期消费：两个 `.so` 里各有一份按不同 CUTLASS 版本展开的代码，可以并存；
- 右边是运行期消费：`site-packages` 里每个包名只有一个目录，装第二个版本会把第一个替换掉。vLLM v0.35.0 用的 Triton 3.8.0 来自 `torch==2.14.0`（PyTorch v2.14.0 的 `.ci/docker/triton_version.txt`），vLLM 自己不能另选；
- 所以**两个都想用 CuTe DSL 的库必须在同一个版本上对齐**，这是工具链里唯一需要跨层协调的地方。vLLM v0.35.0 与 SGLang v1.0.1 钉同一个 `4.8.0`，FlashInfer 0.7.6.post1 写 `>=4.8.0`，在这一项上三者互不冲突。

#### 层看谁写定义，不看谁生成代码

Megatron-LM 的 `swiglu` 有两条路径：

| 环境 | 跑什么 | 代码由谁生成 | 定义在哪 |
|---|---|---|---|
| 装了 Triton | Megatron 手写的 Triton kernel | Triton 编译器 | `megatron/core/fusions/` |
| 没装 | 同一个函数交给 `torch.compile` | Inductor | `megatron/core/fusions/` |

Table: Megatron-LM 的 swiglu 在两种环境里的来源（core_v0.21.0）

第二行里代码由框架的编译器生成，但函数的定义、修改和发版都在 Megatron 自己的仓库，所以两行都归 Megatron（引擎专属层）。

### 4. 一个库该同时维护几种 kernel 语言

工具链可以任选，选几种就成了每个库自己的决定。一个新 kernel 用哪一种写法，[《Kernel DSL 的版图》的「怎么选」](/kernel-dsl-landscape-one-gemm-nine-ways.html#十一怎么选)按硬件和瓶颈给了决策树；这一节换到库的角度：一个团队的仓库里，同时养几种合适。

#### 各层的库现在用了几种

| 库（层） | CUDA C++ / CUTLASS | Triton | CuTe DSL | 其他 |
|---|---|---|---|---|
| vLLM v0.35.0（引擎专属） | `csrc/` 下 145 个 `.cu` | 一千多个 `@triton.jit` 函数 | 线性层、attention、各模型的专用 kernel | Helion（7 个算子）<br/>TileLang（只有 mHC）<br/>FlyDSL（AMD）<br/>CPU：向量类型加 OpenMP |
| SGLang v1.0.1（引擎专属） | `kernels/aot/` 下 44 个 `.cu` | 有 | 有 | Helion、TileLang<br/>FlyDSL、HIP（AMD）<br/>Metal（Apple） |
| Megatron-LM core_v0.21.0（引擎专属） | 1 个 `.cu`（重分片时的拷贝） | `core/fusions/`、`core/ssm/` 等 64 个文件 | 无 | TileLang（一处实验性的 attention） |
| PyTorch v2.14.0（框架与编译器） | ATen 下 320 个 `.cu` | 主要由 Inductor 生成 | `torch/_native/ops/` 下 4 类算子；Inductor 的 GEMM 模板 | HIP（AMD）<br/>Metal（Apple）<br/>CPU：`Vectorized` |
| FlashInfer 0.7.6.post1（独立领域库） | `csrc/`、`include/` 下的模板 | 少数，多在 `experimental/` | 有，量很大 | 8 个手写的 `.ptx`（KDA） |
| TE v2.22.0（独立领域库） | `common/` 下 103 个 `.cu` | `common/triton/` 下 8 个文件 | `common/CuTeDSL/`：MXFP8 的转换 | 无 |

Table: 各层的库用哪几种语言写 kernel（按各版本源码里的文件与 import 统计，不含测试和 third_party）

**说明**：

- **共同的部分是三种**：CUDA C++（含 CUTLASS / CuTe）、Triton、CuTe DSL。CuTe DSL 出现得最晚，已经进了领域库、框架和两个推理引擎；
- **有主次**：TE 和 PyTorch 手写的 kernel 绝大多数还是 CUDA C++，CuTe DSL 各只用在一小块；FlashInfer 的新 kernel 大量用 CuTe DSL；Megatron-LM 手写的 kernel 绝大多数是 Triton；
- **再多出来的主要在推理引擎里**：Helion、FlyDSL 只有引擎用，TileLang 在 Megatron-LM 里还有一处实验性的 attention。引擎要接各方贡献、要跟硬件厂商带来的实现，这是社区项目的结果，不是一个团队该照搬的配置。

#### 每多一种，仓库里要多出什么

一种语言的代价不在写第一个 kernel 的时候，在它留下来之后。vLLM 的仓库里看得见：

| 语言 | 仓库里跟着它的东西 |
|---|---|
| CUDA C++ / CUTLASS | 每个架构各编一份；`CMakeLists.txt` 里一套构建规则，编译时间和 wheel 体积都算在每次发版里 |
| Triton | MoE 一个 kernel 就有 369 个按 GPU 型号命名的调优 JSON；升级 `torch` 会连 Triton 一起换掉 |
| CuTe DSL | `nvidia-cutlass-dsl` 的版本要和同环境的其他库对齐（本章第 3 节） |
| Helion | `vllm/kernels/helion/configs/` 下每个算子一组调优配置，加一套登记与查找配置的代码 |
| TileLang | 首次调用要 JIT，专门写了预热 `jit_warmup_tilelang_helper.py`；CUDA 钉 `0.1.12`、ROCm 钉 `0.1.10`，`tvm-ffi` 要跟着配 |
| FlyDSL | 只给 AMD；`flydsl` 包的版本要满足 AITER 的要求，AITER 一升级，vLLM 自己的 FlyDSL kernel 也跟着换编译器 |

Table: vLLM v0.35.0 为每种 kernel 语言多维护的东西

此外还有一样写不进仓库的：能看懂、敢改它的人。只有一个人会的语言，那个人一走，用它写的 kernel 就只能冻结或重写。

#### 按所在的层决定以哪种为主

下面是本文按维护成本归纳的建议，不是哪个库的规定。上表六个库用的都不止一种，它们有历史和社区贡献的原因；一个团队从头写时，可以更集中。

写新 kernel 之前先查有没有现成的。同一硬件上，领域库已有稳定实现的算子（FP8 GEMM、attention 主路径、采样），直接调用，一种语言都不用加。确实要写时，按团队所在的层选：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个团队按所在的层选以哪种 kernel 语言为主（本文的归纳）
flowchart TB
    Q0{"领域库或厂商库里有现成的？"}
    USE["<b>调用外部库</b><br/>• 不增加语言<br/>• 引擎只写选择与适配"]
    Q1{"团队的代码属于哪一层？"}
    E["<b>引擎：按算子分主次</b><br/>• 小的融合算子：先写 PyTorch 原语交给编译器，不够再用 Triton<br/>• 热点 GEMM、attention：CUTLASS C++ 或 CuTe DSL 选一种"]
    D["<b>领域库：集中在能榨干硬件的写法</b><br/>• 守着性能最关键的几个 kernel<br/>• 选能用到新硬件全部特性的：CUDA C++、CuTe<br/>• 每代硬件都要重调"]
    F["<b>训练框架、模型仓库：尽量不手写</b><br/>• 指 torchtitan 这类建在 PyTorch 之上的，不含 PyTorch 本身<br/>• 默认只写 PyTorch 原语<br/>• 编译器融合不了的个别算子用 Triton"]
    HW["<b>还要支持别的硬件：按硬件加，不按喜好加</b><br/>• AMD：CUDA C++ 经 HIP、Triton 都能复用，核心路径调 AITER<br/>• CPU：向量类型加 OpenMP，矩阵乘先看 oneDNN<br/>• 其他：放进硬件插件，用厂商自己的语言"]
    Q0 -- "有" --> USE
    Q0 -- "没有" --> Q1
    Q1 -- "引擎" --> E
    Q1 -- "领域库" --> D
    Q1 -- "框架或模型" --> F
    E --> HW
    D --> HW
    classDef eng fill:#fde7e9,stroke:#c62828
    classDef dom fill:#e8f5e9,stroke:#2e7d32
    classDef fw fill:#e3f2fd,stroke:#1565c0
    class E eng
    class D,USE dom
    class F fw
```

**说明**：

- **引擎的两种分工不同**：Triton 管数量多、改得勤的小算子，CUTLASS / CuTe 管少数几个决定吞吐的 kernel；
- **领域库求深不求多**：它的使用方要的就是单个 kernel 的极限性能，多一种语言不如把已有的一种多调一代硬件；
- **再加一种要有明确的理由**：新硬件只有它能写，或者在一两个 kernel 上实测过收益。vLLM 的 TileLang 就停在 mHC 这一处，没有铺开；
- 别的硬件怎样经插件接进来，见[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)。

### 5. 小结

- 四层按作用范围从大到小：硬件厂商库、独立领域库、框架与编译器、引擎专属。看的是接口由谁定义、给多大范围用，不是算子算什么，也不是它编在哪个 wheel 里；
- 给一次调用定层问两件事：接口由谁定义、给多大范围用；再问一件它在哪个 wheel，那决定修复怎样到用户。接口由谁的私有数据结构决定（KV 写入的 `slot_mapping`），算子就归谁；
- 依赖只指向作用范围更大的层；领域库靠 C ABI 的核心加薄绑定做到不依赖框架；
- 工具链与分层正交：编译期消费的（CUTLASS）各钉各的，运行期消费的（Triton、CuTe DSL）一个环境只能有一个版本；
- kernel 语言先看外部库有没有现成的，要写时分主次：引擎的小算子用 Triton、热点用 CUTLASS 或 CuTe DSL，领域库集中在能榨干硬件的写法，训练框架和模型仓库尽量不手写（这是本文的归纳）；每多一种，就多一套构建或预热、调优配置和维护的人。

## 三、逐算子归属：一步 decode 与一步训练

### 1. 一步 decode 的算子来源

回到开头的例子：vLLM v0.35.0，两块 H100，TP=2，Llama 3 8B（隐藏维度 4096），bf16。

#### 影响归属的开关：开不开编译

vLLM 里很多算子同时带两种写法：

- `forward_native`：用 PyTorch 原语写，交给 Inductor 融合。**开编译时用它**（默认，优化级别 `-O2`）；
- `forward_cuda`：调 vLLM 自己的 CUDA kernel。**不开编译时用它**（`--enforce-eager`）。

所以同一行模型代码，开不开编译，执行的就是两个包里的代码。

#### 三种配置下，各算子由谁执行

| 计算 | 默认（`-O2`，TP=2，融合 pass 启用且编译区间上界不超过融合上限） | 默认（`-O2`），TP=1 | `--enforce-eager`，TP=2 |
|---|---|---|---|
| 嵌入 | ATen 的 `embedding` | 同左 | 同左 |
| 五个投影 | `F.linear` → cuBLAS | 同左 | 同左 |
| RoPE | Inductor 生成的 Triton kernel | 同左 | vLLM 的 `_C.rotary_embedding` |
| KV 写入 | vLLM 的 `_C_cache_ops.reshape_and_cache_flash` | 同左 | 同左 |
| attention | vLLM 的 FlashAttention 分支：`flash_attn_varlen_func` | 同左 | 同左 |
| all-reduce + 加残差 + RMSNorm | FlashInfer 的 `allreduce_fusion`（一个融合 kernel） | 没有 all-reduce；加残差与 RMSNorm 由 Inductor 生成 | FlashInfer 的 `allreduce_fusion`（只做 all-reduce）+ vLLM 的 `_C.fused_add_rms_norm` |
| SiluAndMul | Inductor 生成的 Triton kernel | 同左 | vLLM 的 `_C.silu_and_mul` |
| logits 汇集 | all-gather → NCCL | 没有 | 同左列一 |
| 采样（top-k / top-p） | FlashInfer 的 `top_k_top_p_sampling_from_logits` | 同左 | 同左 |

Table: 一步 decode 的算子来源：三种配置（vLLM v0.35.0，H100，Llama 3 8B，bf16）

#### 一层 decoder 在四层之间来回跳

把表中 TP=2 且发生融合的那一列，按执行顺序和所属的层排开：

![融合生效时一层 decoder 的 decode 步在四层之间的跳转（vLLM v0.35.0，H100，TP=2）](/img/in-post/operator-library-layering-and-ownership-decode-hops.svg)

**说明**：

- 一层 decoder 的十个步骤里，硬件厂商库占四步（四个投影），独立领域库占三步（attention 和两次融合的 all-reduce + 加残差 + RMSNorm），框架与编译器占两步（RoPE、SiluAndMul），引擎专属只占一步（KV 写入）；
- 引擎自己写的 kernel 只剩一个，但它是唯一读写 vLLM 分页 KV 布局的那一个。哪些算子留在引擎、为什么，是[《算子的放置判据》](/operator-placement-criteria.html)用「与引擎私有状态的耦合」来回答的；
- 32 层每层都这样跳一遍，层外还有嵌入（框架）、lm_head（厂商）、logits 汇集（厂商）和采样（领域库）。

### 2. 同一个 RMSNorm 落在三层

上一节的表里，RMSNorm 那一行在三种配置下是三种来源。

#### 三种归宿由什么决定

- **不开编译**：用 `vllm_c`，即 vLLM 自己的 CUDA kernel，在引擎层；
- **开编译**：用 `native`（PyTorch 原语），由 Inductor 融合生成 kernel，在框架层；
- **开编译且 all-reduce 融合生效**：编译 pass `AllReduceFusionPass` 把「all-reduce 后面紧跟一个 RMSNorm」整个换成 FlashInfer 的 `allreduce_fusion`，在领域库层。

前两种由 vLLM IR 的优先级表选（这层机制上游已宣布弃用，v0.35.0 的 RMSNorm 仍走它，见[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)）。第三种发生得更早：pass 先改了图，RMSNorm 这个节点已经不在，优先级表没有机会被查。

第三种要同时满足这几条：

| 条件 | 例子的取值 |
|---|---|
| 优化级别 `-O2` 及以上，`fuse_allreduce_rms` 没被关掉 | 默认满足 |
| TP > 1，装了 FlashInfer，GPU 是 Hopper 或 Blackwell 数据中心一族 | TP=2，H100 |
| 这张图的编译区间上界不超过融合上限 | TP=2 上限 8192 个 token，decode 的 batch 64 在内 |
| 图里真有「all-reduce 接 RMSNorm」，且 eps 是 1e-5 或 1e-6 | Llama 3 是 1e-5 |

Table: RMSNorm 被换成 FlashInfer 融合 kernel 的条件（vLLM v0.35.0）

pass 怎样在图里找到并替换这两个节点，见[《通信算子》](/communication-operators-all-reduce-and-overlap.html#3-编译和后面的-rmsnorm-合成一个-kernel)；融合上限随 TP 变小的原因和换算，见[《算子在库之间的流动》的「H100 上接到多大」](/operators-flowing-between-libraries.html#5-h100-上接到多大三条路径按大小分工)。把条件排成一张图：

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

#### 怎样确认这一次跑的是谁

用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，按顺序看三处：

| 顺序 | 日志 | 说明 |
|---:|---|---|
| 1 | `Flashinfer max size: 64 MB, Maximal number of tokens …: 8192` | 融合 pass 打开了，以及它的 token 上限 |
| 2 | `Replaced N patterns` | 这张图里替换了几处；N 为 0 就是一处都没匹配上。别的融合 pass 也打同样的话，要看日志前缀是 `allreduce_rms_fusion.py` 的那一行 |
| 3 | `Selected implementations: rms_norm=…` | 没被融合的 RMSNorm 选了哪个实现 |

Table: 确认 RMSNorm 由谁执行的三行日志（vLLM v0.35.0）

第 1 行没出现，而出现了 `AllReduce fusion pass is disabled for tp_size <= 1.` 或 `Flashinfer is not installed or comm module not found` 一类警告，说明 pass 没打开，原因就在警告里。怎样系统地观测选择结果，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

#### 认错层的后果：改了代码却没有任何效果

- **现象**：kernel 团队在 vLLM 的 `csrc` 里优化了 `fused_add_rms_norm` 的 CUDA kernel，用默认配置、TP=2 起服务测性能，数字一点没变；
- **原因**：默认开编译，这个 kernel 根本没被调用。融合成功的 RMSNorm 由 FlashInfer 执行，没融合的由 Inductor 生成，两种情况都轮不到 `vllm_c`；
- **怎样测到自己的 kernel**：加 `--enforce-eager`，让执行落回引擎专属层。只关这一个 pass（`--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`）不够，编译还开着，RMSNorm 会落到 Inductor 生成的 kernel 上。这个开关适合用来判断问题是不是出在 FlashInfer 的融合 kernel 里。

反过来，FlashInfer 的融合 kernel 算错了，报给 vLLM 改 `csrc` 也修不好：要报给 FlashInfer，修好后再等 vLLM 改钉版本（第四章第 3 节）。**先按调用点定层，再决定改哪份代码、找哪个团队**。

### 3. 一步训练的两种分层

[《训练侧算子》](/training-side-operators.html)里的两种做法，torchtitan 默认只用 PyTorch 提供的算子，Megatron-LM 再加一个 TE。下面把同一步训练按两种做法各走一遍。

#### 每个算子各归哪一层

按执行顺序排开，每一格涂上它所属那一层的颜色：

![同一步训练的两种分层：torchtitan 与 Megatron-LM + TE 每个算子归哪一层](/img/in-post/operator-library-layering-and-ownership-train-layers.svg)

左边一列几乎全是框架的蓝色，右边一列绿色（领域库）和红色（引擎）占了大半，两列底下都落在同样的厂商库上。每一格具体是谁：

| 计算 | PyTorch 原生：torchtitan v0.5.0 | 层 | Megatron-LM core_v0.21.0 + TE v2.22.0 | 层 |
|---|---|---|---|---|
| 归一化 | ATen 的 `_fused_rms_norm` | 框架 | TE 的 `TELayerNormColumnParallelLinear`（和 QKV 投影融在一起） | 领域库 |
| 投影 | `nn.Linear` → cuBLAS | 厂商 | TE 内部的 GEMM → cuBLASLt | 领域库调厂商 |
| attention | PyTorch 的 `varlen_attn`：先试 cuDNN，再试 FlashAttention；可选 FlexAttention | 框架调厂商；FlashAttention 与 FlexAttention 在框架 | TE 的 `TEDotProductAttention`：FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现三选一 | 领域库 |
| MLP 激活 | `F.silu(gate) * up`，默认由 `torch.compile` 融合 | 框架 | `TritonSwiGLUFunction`（手写 Triton kernel） | 引擎 |
| 损失 | `F.cross_entropy` | 框架 | `fused_vocab_parallel_cross_entropy` | 引擎 |
| 优化器 | PyTorch 的 `AdamW`（`fused` 实现） | 框架 | TE 的 `FusedAdam` → Apex 的 `FusedAdam` → PyTorch 的 `AdamW` | 领域库 → 领域库 → 框架 |
| 通信 | `torch.distributed` → NCCL | 厂商 | `torch.distributed` → NCCL | 厂商 |

Table: 一步训练的算子归属：PyTorch 原生与 Megatron-LM + TE

**说明**：

- **这是两种分层策略**：torchtitan 几乎把一切放在框架层；Megatron-LM 把最重的三块（归一化加投影、attention、优化器）交给 TE，自己留下 SwiGLU、词表切分的交叉熵这类融合，`megatron/core` 下有 47 个文件导入 TE；
- torchtitan 的 attention 这一格要拆开看：`varlen_attn` 的后端选择在框架层，它选中的 cuDNN 后端在厂商层，FlashAttention 后端用的是领域库的 kernel 源码，入口和交付都是框架的（第二章第 1、2 节）；
- Apex 是 NVIDIA 维护的 PyTorch 扩展库，被多个训练框架使用，归独立领域库。Megatron 的优化器三级回退，前两级都在领域库，最后一级才回到框架。

#### 两种分层各换来什么、付出什么

| | torchtitan：全放框架层 | Megatron-LM + TE：重算子交给领域库 |
|---|---|---|
| 换来 | 算子的依赖只有一个 `torch`，出了问题先查一个仓库<br/>`torch.compile` 能跨算子融合，换激活、换归一化不用等别人<br/>PyTorch 支持的硬件都能跑 | 线性层和 attention 都有 FP8，scale 有几种定法可选<br/>归一化和投影并成一次调用，少一次中间结果的读写<br/>TE 约 4 周一版，新 GPU 的 kernel 不用等 PyTorch 的 8 周 |
| 付出 | 归一化和投影不会并成一次调用，保存什么由自动求导和分区器决定<br/>FP8 要另装 torchao，只替换线性层，要 Blackwell 及以后<br/>改进要等 PyTorch 约 8 周一版 | `torch`、TE、Megatron-LM 三个版本要互相配得上，代码里 142 处 `is_te_min_version`<br/>TE 的 kernel 只面向 NVIDIA GPU<br/>融合边界由 TE 定，模型改一处归一化，就要等 TE 支持或退回不融合的写法<br/>checkpoint 多一份 `_extra_state` |
| 适合 | 模型结构还在变、要跨硬件、想读懂全部代码 | 结构固定的大规模预训练，单位时间的算力最值钱 |

Table: 两种训练分层各换来什么、付出什么

#### 用一个改动比较：把 RMSNorm 的 eps 改成每层一个可学习的参数

- torchtitan 一侧：在模型代码里用 PyTorch 原语写新的归一化，自动求导给出反向，`torch.compile` 把它和相邻算子融合，当天就能训；
- Megatron-LM + TE 一侧：归一化在 TE 的 `LayerNormLinear` 里面，`eps` 是构造时传进去的一个数。要么等 TE 加这个参数再发版，要么把归一化拆出来自己写、投影改用 TE 不带归一化的 `Linear`，这一层就少了那次融合。

**放进领域库，换来成熟、更快的 kernel，付出改动的自由**。推理侧把 all-reduce + RMSNorm 交给 FlashInfer，换来和付出的也是这两样。

#### 优化器归哪一层，由部署环境决定

表里 Megatron-LM 的优化器写了三个来源。实际用哪个，在导入时决定：

```python title="megatron/core/optimizer/__init__.py：优化器的三级回退（core_v0.21.0，节选）"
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
            f'Transformer Engine and Apex are not installed. Falling back to Torch optimizers.'
        )
        # !ref opt-torch +2
        from torch.optim import SGD
        from torch.optim import AdamW as Adam
```

节选去掉了 `USING_PYTORCH_OPTIMIZER` 的三处赋值和三行注释。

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
- 怎么查：训练日志里出现 `Falling back to Torch optimizers.`，就是落到了框架层。要确认，打印 `megatron.core.optimizer.Adam.__module__`，得到的模块路径就是答案。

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
| PyTorch（框架） | 2.12.0（05-11）<br/>2.13.0（07-03）<br/>2.14.0（08-27）<br/>2.15.0（10-28）<br/>2.16.0（12-11） | 53、55、62、44 | 约 8 周 |
| TE（领域库） | v2.18（08-04）<br/>v2.19（09-04）<br/>v2.20（09-30）<br/>v2.21（10-30）<br/>v2.22（12-04） | 31、26、30、35 | 约 4 周 |
| FlashInfer（领域库） | 0.7.2（10-15）<br/>0.7.3（11-04）<br/>0.7.4（11-11）<br/>0.7.5（11-18）<br/>0.7.6（11-25）<br/>0.7.7（12-10）<br/>0.7.8（12-16） | 20、7、7、7、15、6 | 约 1.5 周 |
| vLLM（引擎） | v0.31.0（10-02）<br/>v0.32.0（10-17）<br/>v0.33.0（10-31）<br/>v0.34.0（11-14）<br/>v0.35.0（12-07） | 15、14、14、23 | 约 2 周 |
| SGLang（引擎） | v0.5.20（09-18）<br/>v0.5.21（09-30）<br/>v0.5.22（10-14）<br/>v0.5.23（10-29）<br/>v1.0.0（11-30）<br/>v1.0.1（12-19） | 12、14、15、32、19 | 约 2.5 周 |

Table: 各层代表库的发版间隔（tag 所指提交的日期，2026 年除特别注明）

表里每个日期都能自己复核：[tag](# "tip: git 里给某个提交起的固定名字，发版时打一个，例如 v0.35.0。tag 指向的提交就是这一版的源码。") 指向一个提交，在库的源码检出里运行 `TZ=UTC git log -1 --date=format-local:%F --format=%cd v0.35.0`，打印的就是那个提交的 UTC 日期（vLLM 这一行得到 2026-12-07）。相邻两版的日期相减就是间隔：vLLM v0.33.0（10-31）到 v0.34.0（11-14）是 14 天。

**说明**：

1. **厂商库和框架明显更慢**：厂商库约 14 周一个小版本，框架约 8 周；领域库 1.5 到 4 周，引擎 2 周出头，这两层差不多；
2. **领域库内部差别很大**：TE 跟训练框架的节奏，一个月一版；FlashInfer 跟推理引擎的节奏，常常一周一版，中间还插 `.post` 补丁（vLLM v0.35.0 钉的 0.7.6.post1 就是 12-03 的一个补丁）；
3. 两个推理引擎平时都是两周一版，年底都放慢了：vLLM v0.35.0 用了 23 天，SGLang 的 v1.0.0 用了 32 天，v1.0.1 用了 19 天。

### 2. 下层的版本经上层钉版本才到达引擎

一个库的新版本发出来，不等于上层的用户能用上。它要沿着依赖，被上一层写进自己的版本约束、再随上一层发版。

#### 上层钉住的是哪一版

![2026 年 9 月到 12 月各库的发版时间线与钉版本关系](/img/in-post/operator-library-layering-and-ownership-release-timeline.svg)

**说明**：

- 圆点是版本线上的 tag，小竖线是补丁或 `.post` 版本；带圈的是被上层钉住的那一版，红字写明被谁钉，钉的版本在图左边界之外的用「←」标出；
- vLLM v0.35.0（12-07）钉 `flashinfer-python==0.7.6.post1`（12-03），中间只隔 4 天。这个间隔时长时短：从 v0.28.0 到 v0.35.0 的八版，钉住的 FlashInfer 发布 3 到 18 天之后，vLLM 才发版。SGLang v1.0.1（12-19）钉 0.7.7（12-10），隔 9 天，当时更新的 0.7.8 已经发布 3 天，没有被采用；
- vLLM v0.35.0 钉 `torch==2.14.0`（08-27），在图的左边界之外。2.15.0 在 10-28 就发布了，vLLM 隔了 40 天的这一版仍然没有换；SGLang v1.0.1 换到了 2.15.0，而 2.16.0 这时已经发布 8 天；
- NCCL 走得最远：PyTorch 2.14.0 的 CUDA 13.0 wheel 钉 `nvidia-nccl-cu13==2.30.7`，这一版的 tag 在 2026-06-04；图里 NCCL 那三个更新的版本，都还没有随 PyTorch 到引擎手里。TE 一行是另一种情况：Megatron-LM core_v0.21.0（12-17）的开发环境钉的不是 tag，而是 11-17 的一个提交 `d05e4b8`，比 v2.22 的 tag 早 17 天，用的是还没发布的版本。

#### NCCL 2.30.7 走到 vLLM 用了多久

| 环节 | 版本 | 日期 | 与上一环的间隔 |
|---|---|---|---:|
| NCCL 发版 | 2.30.7 | 2026-06-04 | — |
| PyTorch 钉住它 | 2.14.0 的 CUDA 13.0 wheel | 2026-08-27 | 84 天 |
| vLLM 第一次钉住这个 PyTorch | v0.33.0 | 2026-10-31 | 65 天 |
| 本文用的 vLLM | v0.35.0，仍钉 PyTorch 2.14.0 | 2026-12-07 | 37 天 |

Table: NCCL 2.30.7 到达 vLLM v0.35.0 的路径

NCCL 2.30.7 发布 149 天之后，才第一次随 vLLM 到用户手里；到 v0.35.0 那天它已经发布 186 天，这期间 NCCL 又发了 2.31.2、2.32.3、2.32.6、2.32.7 四个版本。**下层的新版本到达引擎的延迟，是沿途每一层钉版本延迟的和**。

#### 怎样查一台机器上的 NCCL 版本

有三个地方可以看：

1. pip 装的 wheel：`pip show nvidia-nccl-cu13` 的 `Version` 一行，按上表是 `2.30.7`；
2. PyTorch 编译时用的 NCCL：`python -c "import torch; print(torch.cuda.nccl.version())"`，打印 `(2, 30, 7)`。注意这是编译时写进去的常量，不是运行时加载的库；
3. vLLM 的 pynccl 实际加载的库：TP > 1 时 rank 0 的启动日志里有一行 `vLLM is using nccl==2.30.7`。这个字符串由 `ncclGetVersion` 返回的整数拆出来：NCCL 把版本编码成 主版本 × 10000 + 次版本 × 100 + 补丁号，2.30.7 就是 23007，pynccl 取第 1 位、第 2–3 位、第 4–5 位得到 `2.30.7`。

第 3 条是运行时真正调到的版本。它和前两条不一致，先查是不是设了 `VLLM_NCCL_SO_PATH`（下一节）：设了它，pynccl 用的就不是 `torch` 钉住的那一版。

### 3. 节奏差决定改动要等多久

#### 改动落在不同的层，各要等多久

一处修复要过的关是：合入某一层、等这一层发版、等上面每一层把它钉进去再发版。

| 改动落在 | 用户拿到它要经过 | 通常的等待 | 最晚 |
|---|---|---|---:|
| 引擎专属（vLLM `csrc`） | vLLM 下一个版本 | 2 到 3 周以内 | 23 天 |
| 独立领域库（FlashInfer） | FlashInfer 发版，vLLM 改钉版本，vLLM 发版 | 1 到 5 周（FlashInfer 1 到 2 周一版，再等 3 到 18 天随 vLLM 发出） | 38 天 |
| 框架与编译器（PyTorch） | PyTorch 发版，vLLM 改 `torch==`，vLLM 发版 | 2 到 4 个月（PyTorch 8 周一版，2.14.0 又过了 65 天才进 vLLM） | 127 天 |
| 硬件厂商库（NCCL） | NCCL 发版，PyTorch 改 wheel 依赖，PyTorch 发版，vLLM 改 `torch==` | NCCL 2.30.7 用了 149 天 | 309 天 |

Table: 一个改动落在不同层时，到达 vLLM 用户的路径与等待

「最晚」按最坏情况算：修复刚错过这一层的一次发版，等满一整个发版间隔，再加上面每一层钉版本的延迟：

![一个修复合入不同的层之后，最晚多少天随 vLLM 到达用户](/img/in-post/operator-library-layering-and-ownership-arrival-delay.svg)

**说明**：

- 发版间隔取各库最近几个版本里最长的一次：vLLM 23 天、FlashInfer 20 天、PyTorch 62 天、NCCL 118 天；
- 钉版本的延迟：FlashInfer 到 vLLM 取 v0.28.0 到 v0.35.0 八版里最长的 18 天（在 3 到 18 天之间）；另外两段各只算了一次，NCCL 2.29.7（02-27）到 PyTorch 2.13.0（07-03）126 天，PyTorch 2.14.0（08-27）到 vLLM v0.33.0（10-31）65 天。vLLM 也会跳过一个 PyTorch 版本：2.12.0（05-11）没有被任何一版钉住，v0.26.0 还是 2.11.0，v0.27.0（08-10）直接换成 2.13.0，2.12.0 里的修复等了 91 天；
- 领域库 20 + 18 = 38 天，框架 62 + 65 = 127 天，厂商库 118 + 126 + 65 = 309 天。**每往下一层，等待就叠加一段**。这是按上面几次算的较坏情况：碰巧赶上发版时，FlashInfer 的修复几天就能随 vLLM 发出去。

一个算子的契约还在随新模型变，就要避开长的等待，这是[《算子的放置判据》](/operator-placement-criteria.html)里「发版与交付节奏」那条判据的来源。

#### 修复写在出错的那一层，止血写在离用户最近的那一层

例子：vLLM v0.35.0 上线后发现，默认配置 TP=2 时某个模型的 RMSNorm 输出不对，要在两周内让用户拿到修复。

1. 先按调用点定层：用 `Replaced N patterns` 和 trace 确认出问题的调用走了 FlashInfer 的 `allreduce_fusion`（第三章第 2 节的四个条件都满足）。确认之后，出问题的代码在独立领域库；
2. 正路是修 FlashInfer：FlashInfer 发版（1 到 2 周一版），vLLM 把 `flashinfer-python==0.7.6.post1` 改成新版本，再随 vLLM 发版（又是 2 周左右）。按上表要 1 到 5 周，两周的期限没有把握；
3. 先在引擎这一层止血：vLLM 下一版对受影响的配置关掉这个 pass（`fuse_allreduce_rms` 为假），RMSNorm 落回 Inductor 生成的实现，两周左右到用户手里；FlashInfer 修好、vLLM 改钉版本之后，再把 pass 打开；
4. 比 vLLM 发版更快的是部署者自己：启动参数里写 `-cc '{"pass_config": {"fuse_allreduce_rms": false}}'`（`-cc` 是 `--compilation-config` 的简写），当天就绕过融合 kernel，不等任何一方发版。

![TP=2 的 RMSNorm 出错时，止血与修复各自到达用户的时间](/img/in-post/operator-library-layering-and-ownership-fix-vs-stopgap.svg)

**说明**：

- 横轴是发现问题之后的周数，按第四章第 1 节的节奏画：vLLM 约 2 周一版，FlashInfer 1 到 2 周一版，图里按慢的画。第 2 周的期限之前，能到用户手里的只有上面两行：部署者改启动参数（第 0 天）和 vLLM 下一版的止血；
- 修复要串过两个发版单位：FlashInfer 发版之后，vLLM 才能把 `flashinfer-python==0.7.6.post1` 改成新版本，再等自己的下一版，顺利时第 4 周到达，FlashInfer 或 vLLM 的排期错过一班就拖到第 6 周；
- 修复到达之后，vLLM 重新打开 pass，部署者也该删掉启动参数里的覆盖：留着它，这个配置就一直拿不到融合带来的收益。

反过来做，把引擎急着要的改动直接提进 PyTorch（比如在 Inductor 里为某个模型加特判），按上表要等 2 到 4 个月才回到 vLLM 用户手里，而且这段特判从此由 PyTorch 团队维护、服务所有 PyTorch 用户，作用范围和维护者都错了位。

#### 不等钉版本的办法：`VLLM_NCCL_SO_PATH`

厂商库那条链最长，引擎为它留了一个口子：vLLM 的 `find_nccl_library` 先看环境变量 `VLLM_NCCL_SO_PATH`，设了就加载指定的 `libnccl.so`，不用 `torch` 带来的那个。代价是这时 vLLM 自己的 pynccl 和 PyTorch 的 `torch.distributed` 可能用着两个不同版本的 NCCL，兼容性由部署者负责。

### 4. 小结

- 发版间隔：厂商约 14 周、框架约 8 周，领域库 1.5 到 4 周、引擎 2 周出头；
- 下层版本到达引擎的延迟是沿途钉版本延迟之和：vLLM v0.35.0 默认的 NCCL 已经发布 186 天；
- 改动落在哪一层，决定它多久能到用户手里：最晚引擎 23 天、领域库 38 天、框架 127 天、厂商库 309 天；
- 修复写在出错的那一层，止血写在离用户最近的那一层：部署者当天就能用 `-cc` 关掉出错的 pass，vLLM 下一版再默认关掉。

## 五、层间的契约签成什么形式

> **FlashInfer 的 MoE 专家并行后端 `nccl_ep` 在 Blackwell GPU 上需要 NCCL ≥ 2.30.7，它为什么不把这个下限写进安装依赖？[^q4]**

### 1. 四种契约形式

#### 契约是什么，为什么要写成机器能查的形式

**契约**是上层对下层的假设：「我这样调用你，你给我这样的结果」。假设只写在文档里，下层一改，上层要到出错才知道；写成机器能检查的形式，就能在某个固定的时刻被拦下来。

#### API 没变，ABI 也可能变

契约里最容易忽略的是 **ABI**（Application Binary Interface，应用二进制接口）。API 是源码里怎么写，ABI 是编译好的 `.so` 之间怎么互相调用：函数叫什么符号名、参数放在哪、对象的每个字段在第几个字节。**源码一个字没改，ABI 也可能变**：

![API 没变、ABI 变了：旧 .so 读错位置（示意）](/img/in-post/operator-library-layering-and-ownership-abi-layout.svg)

#### 源码里的四种形式

| 契约形式 | 写在哪里 | 什么时候检查 | 例子 |
|---|---|---|---|
| 精确的 wheel 版本（`==`） | `requirements`、`pyproject.toml`、wheel 元数据 | 安装时，由 pip 解析 | PyTorch 2.14.0 钉 `nvidia-nccl-cu13==2.30.7`<br/>vLLM 钉 `torch==2.14.0`、`flashinfer-python==0.7.6.post1`<br/>TE 元包钉 `transformer_engine_torch==2.22.0` |
| 版本范围加运行时探测 | 依赖里只写下限或不写；代码里查已安装的版本 | 安装时只查范围，其余到运行时 | Megatron-LM 的 `te` 可选依赖不写版本，代码里 142 处 `is_te_min_version`<br/>FlashInfer 的 `torch` 不写版本，NCCL 下限在运行时检查 |
| C ABI | C 头文件里的函数签名 | 加载 `.so`、查找符号时 | vLLM 的 pynccl 用 ctypes 声明 21 个 NCCL 函数<br/>TE 的 `nvte_*` 函数<br/>FlashInfer 的 TVM FFI 导出 |
| 算子 schema 与 Python API | schema 字符串；Python 函数签名 | schema 在注册时；Python API 在调用时 | `_C_cache_ops::reshape_and_cache_flash` 的 schema<br/>`flashinfer.sampling.top_k_top_p_sampling_from_logits` |

Table: 层间契约的四种形式

本章第 2 到 5 节按层间的边界逐个看：厂商库与框架、引擎与厂商库、领域库与上层、框架与引擎。

### 2. 厂商库与框架：精确的 wheel 版本

#### 框架用 `==` 把厂商库钉到补丁号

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

#### 领域库只能在运行时探测，不能在安装时要求

框架钉死之后，同一个环境里别的包就没法再对厂商库提要求。FlashInfer 的 `nccl_ep` 后端在 Blackwell 上要 NCCL ≥ 2.30.7，PyTorch 2.13.0 的 wheel 钉的却是 `==2.29.7`。假如 FlashInfer 把下限写进安装依赖：

![nvidia-nccl-cu13 的版本约束求交（版本不按比例）](/img/in-post/operator-library-layering-and-ownership-pip-conflict.svg)

**说明**：

- `==2.29.7` 只允许一个点，`>=2.30.7` 允许 2.30.7 往右的一段，两者没有交点；
- 无解时 pip 不会报「FlashInfer 的约束不合理」，而是回头换 `torch`。FlashInfer 的 `requirements.txt` 注释写明，在 aarch64 上它一路退到了只有 CPU 的 torch 2.10.0；
- 所以 FlashInfer 不写这个下限，改在运行时查：只在用 `nccl_ep` 后端、GPU 是 Blackwell 时比较版本，不够就抛 `MoEEpConfigError`。H100 上不查这一项；
- PyTorch 2.14.0 换成 `==2.30.7` 之后，这一处冲突不存在了，FlashInfer 0.7.6.post1 仍然不写下限：下次要用 2.31 的功能，同样的问题会再来一遍。

**厂商库的版本归框架这一层拥有，领域库在安装元数据里对它表态，就是把约束写错了层**。第四章 NCCL 那条长链也是这样来的：在一个装了 `torch` 的环境里，厂商库的版本只有一个来源。运行时探测的代码、`torch` 被换成 CPU 版时怎样排查，见[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

### 3. 引擎直接签 C ABI：pynccl

#### 契约就是一份手抄的函数声明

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

#### 加载 `.so` 时把 21 个函数绑定好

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
                elif func.name in ("ncclCommQueryProperties", "ncclGetLastError"):
                    continue
                elif func.name in ("ncclCommSuspend", "ncclCommResume"):
                    if current_platform.is_rocm():
                        continue
                raise
        NCCLLibrary.path_to_dict_mapping[so_file] = _funcs
    self._funcs = NCCLLibrary.path_to_dict_mapping[so_file]
```

节选去掉了 `CDLL` 外面那层打印错误信息的 `try`；两个窗口注册函数缺失时的处理（打印警告，ROCm 上 `continue`）折成了 `...`；前两个可选函数原来各占一个 `elif`，这里并成一个。

![pynccl 加载 libnccl.so.2 后的对象：两个类级缓存与 _funcs 表（vLLM v0.35.0）](/img/in-post/operator-library-layering-and-ownership-pynccl.svg)

**说明**：

- [路径](#find-so)由 `find_nccl_library` 决定：环境变量 `VLLM_NCCL_SO_PATH` 有值就用它，否则 CUDA 上是 `libnccl.so.2`、ROCm 上是 `librccl.so.1`（`vllm/utils/nccl.py`）；
- 两个缓存都是类属性、按路径做键，同一个进程里多个通信器共用一份 `CDLL` 和一份 `_funcs`，21 个符号只查一次；
- [绑定](#bind)就是给 ctypes 的函数对象设上 `restype`、`argtypes`：之后调用时 ctypes 按这份声明把 Python 值转成 C 参数，**声明写错了，ctypes 照样按错的布局传**；
- [缺了可以跳过](#optional)的函数分两种：查属性和取错误信息的两个，在哪都能跳过；注册窗口和暂停、恢复通信器的四个，只在 ROCm 上能跳过，因为 RCCL 里没有。所以 CUDA 上用 `VLLM_NCCL_SO_PATH` 指向更旧的 NCCL，缺了后面这几个，照样报错；其余缺一个也报错，pynccl 整个停用，vLLM 退回别的通信路径。

#### 排查：设了 `VLLM_NCCL_SO_PATH` 之后多卡通信行为变了

- 查什么：启动日志里 `Found nccl from environment variable …` 说明用的是指定的库，`vLLM is using nccl==…` 是它的实际版本；出现 `Failed to load NCCL library from …`，是那个文件打不开；
- 怎么改：版本对上了、行为仍然异常，就怀疑那个库的函数参数布局和 vLLM 的声明不一致。最直接的修法是去掉这个环境变量，回到 `torch` 钉住的那一版。

### 4. 领域库与上层：Python API 加版本约束

#### vLLM 与 FlashInfer：函数签名加一个 `==` 版本

vLLM 用 FlashInfer 采样，依赖的是一个 Python 函数的签名：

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

- [调用](#call)依赖三件事：函数名、前三个参数的位置、`deterministic` 这个关键字。FlashInfer 改了其中任何一个，vLLM 要到第一次采样时才发现，下图是三种改法的后果；
- 文档字符串写明了数值上的约定：输出和「先过滤、再按概率抽样」只在统计上等价，不逐位相同。**领域库给上层的数值承诺，要写在调用处**；数值契约怎样分级，是[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)的内容。

![上游改 Python 函数签名的三种后果](/img/in-post/operator-library-layering-and-ownership-api-contract.svg)

#### Megatron-LM 与 TE：不钉版本，运行时再查

Megatron-LM 的几个类直接继承 TE 的类，可安装依赖里只写了包名，没写版本。兼容性靠代码里的探测，版本不够就不开某个功能：

```python title="megatron/core/transformer/transformer_config.py：按 TE 版本开关功能（core_v0.21.0，节选）"
if self.moe_single_grouped_weight or self.moe_single_grouped_bias:
    ...
    if not is_te_min_version("2.14.0"):
        raise ValueError(
            "moe_single_grouped_weight and moe_single_grouped_bias require "
            f"transformer-engine>=2.14.0, but your version is {get_te_version()}."
        )
```

`is_te_min_version` 本身只有一个比较：

```python title="megatron/core/utils.py：get_te_version 与 is_te_min_version（core_v0.21.0，节选）"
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

**例子**：打开 `moe_single_grouped_weight` 这个功能，要求 TE 不低于 2.14.0：

- 环境里装的是 v2.22：按版本号规则比较，[`2.22.0 >= 2.14.0` 成立](#te-cmp)，通过；
- 装的是 v2.13：抛 `ValueError`，信息里写明要求的版本和实际的版本。

版本号[只读一次、缓存](#te-cache)在模块级变量里，进程中途换不了。

`megatron/core` 里这样的探测一共 142 处，要求的最低版本从 0.8.0 一直到 2.21.0。**一个宽松的版本约束，要用代码里分散的版本分支来补**：Megatron-LM 能同时跑在很多个 TE 版本上，代价是每个分支都要有人测试。Megatron-LM 自己的开发环境（`[tool.uv.sources]`）把 TE 钉在 git 提交 `d05e4b8`（v2.21 与 v2.22 两个 tag 之间）。

### 5. 框架与引擎：精确版本加 stable ABI 审计

这条边界上有两层保护，各管一种不兼容。

#### 精确版本：管 Python 层的行为

vLLM v0.35.0 在三个地方写了同一个 PyTorch 版本：安装时的 `requirements/cuda.txt`、构建时的 `pyproject.toml` 和 `CMakeLists.txt`，都是 `2.14.0`。编译 pass、`torch.library`、Inductor 的行为没有跨版本的承诺，只能钉死。

#### stable ABI：管 `.so` 与 libtorch 的二进制接口

普通 C++ 扩展和 stable ABI 扩展的差别，在 `.so` 里记下的是什么：

![普通 C++ 扩展与 stable ABI 扩展对 libtorch 的依赖](/img/in-post/anatomy-of-an-operator-abi-stacks.svg)

**说明**：

- 图里的 2.14 和 2.15 是拿两个相邻的 PyTorch 版本举例：扩展对着前一个编译，换到后一个时会怎样；
- 左边的普通 C++ 扩展按编译时的 `TensorImpl` 内存布局直接读字段。换一个 PyTorch 版本，只要布局变了，旧 `.so` 读到的就是错的位置，而且不报错；
- 右边的 stable ABI 扩展只调用 `aoti_torch_*` 这类 `extern "C"` 函数，布局由 libtorch 自己解释，PyTorch 承诺这组函数跨版本保留；
- vLLM 的 CI 用 `.buildkite/check-torch-abi.py` 审计 wheel 里每个 `.so`，用了不稳定接口、又不在白名单上的，构建失败。白名单只剩两个 ROCm 的旧扩展。v0.28.0 时还有第三项，是编进 vLLM wheel 的 DeepGEMM：**领域库的代码由上层交付时，它的 ABI 问题也一起交给了上层**。

白名单的写法、CI 失败时怎样修，见[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

### 6. 契约在什么时候被检查

#### 五个时刻，越晚越贵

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
- **契约越松，越需要测试来补**。Megatron-LM 选宽松，靠的是 142 处版本分支各自有测试；vLLM 选精确，换来的是第四章那条长链。

#### 按时刻查症状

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

#### 三条边界各交付什么

算子相关的团队大致有四类：写模型的算法团队，维护框架或引擎的团队，写 kernel 的团队（可能在引擎内部，也可能是 FlashInfer、TE 这样的独立库），硬件厂商。它们之间有三条边界，每条边界交付的东西不同：

| 边界 | 交付物 | 谁验收 | 源码里的例子 |
|---|---|---|---|
| 算法团队 → 框架 / 引擎团队 | 用 PyTorch 原语写成、能跑通的模型代码；它就是数值上的定义 | 框架 / 引擎团队 | vLLM `CustomOp` 的 `forward_native`<br/>SGLang `BaseFusedOp` 必须有的 `forward_native` |
| 框架 / 引擎团队 ↔ kernel 团队 | 算子 schema、参考实现、按数据类型的容忍度、固定形状集合上的性能基准 | 框架 / 引擎的测试与回归体系，自动执行 | 正确性：`tests/kernels/core/`<br/>性能：`benchmarks/kernels/` |
| 框架 ↔ 硬件厂商 | C ABI、wheel 版本、覆盖矩阵（哪些算子在哪些数据类型上可用） | 框架的 CI | PyTorch 钉 `nvidia-*` 并校验 NCCL 源码 tag |

Table: 三条组织边界与各自的交付物

**正确性与性能的承诺都签在契约这一层**：schema、参考实现、容忍度、基准形状都属于算子的契约（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)），由框架一方持有；kernel 团队交付的实现要在这份契约上自动验收，而不是在某个 kernel 的实现细节里约定。

#### 例子：给 SiluAndMul 交付一个新 kernel，怎样验收

SiluAndMul 是 SwiGLU 的激活：输入切成两半，`silu(前一半) × 后一半`。在 vLLM 里它是一个 `CustomOp`，`forward_native` 是参考实现，`forward_cuda` 调 `csrc` 里的 kernel。测试 `tests/kernels/core/test_activation.py` 拿两者比：

```python title="tests/kernels/core/test_activation.py：test_act_and_mul（v0.35.0，节选）"
x = torch.randn(num_tokens, 2 * d, dtype=dtype)
if activation == "silu_and_mul":
    layer = SiluAndMul(compile_native=False)
...
out = layer(x)
ref_out = layer.forward_native(x)
if activation in ["swigluoai_and_mul", "swiglustep_and_mul"]:
    ...
    # !ref tol +2
    torch.testing.assert_close(
        out, ref_out, atol=get_default_atol(out), rtol=_get_rtol(out)
    )
else:
    # !ref exact
    torch.testing.assert_close(out, ref_out, atol=0.0, rtol=0.0)
```

节选省略了其余激活函数的分支、两张容忍度表和最后的 `opcheck`。

拿一组数走一遍：bf16，前一半是 `[4]`，后一半是 `[3]`。kernel 团队想把两步并成一步，全程用 fp32 算、最后只舍入一次。

```mermaid
%% 图：一个 SiluAndMul 新 kernel 跨过「引擎团队 ↔ kernel 团队」边界的验收过程（bf16，前一半 4，后一半 3）
sequenceDiagram
    participant A as 算法团队
    participant E as 引擎团队（vLLM）
    participant K as kernel 团队
    participant T as 测试（tests/kernels/core/）
    A->>E: 模型代码里的 F.silu(gate) * up
    Note over E: 写成 CustomOp，forward_native 就是参考实现
    E->>K: 契约：输入输出形状、forward_native、容忍度 atol 0 / rtol 0
    K->>T: 新 kernel：fp32 里连乘，最后舍入一次，得 11.8125
    Note over K,T: 参考实现先把 silu(4) 舍入成 3.921875<br/>再乘 3、舍入，得 11.75<br/>差 0.0625，允许 0
    T-->>K: 不通过
    K->>T: 改成同样舍入两次，得 11.75
    T-->>K: 通过
```

**说明**：

- 只舍入一次的结果离精确值 11.7842 更近，仍然不通过。**契约约定的是和参考实现一致，不是谁更准**。想用更准的写法，要先和引擎团队改契约；
- 容忍度按算子定，也写在测试里：SiluAndMul 要求[逐位相同](#exact)；同一个测试里的 `swigluoai_and_mul`、`swiglustep_and_mul` 允许[按数据类型的误差](#tol)，bf16 是 atol 1e-3、rtol 2e-2；
- kernel 团队不需要知道这个激活在哪个模型里、什么配置下被调用，引擎团队也不需要读 kernel 的实现：**边界两边只通过契约交流**。

两个结果 11.75 和 11.8125 是 PyTorch 2.2.2 在 CPU 上按上面两种写法算出来的。

### 2. 正确性基准：先用 PyTorch 原生实现跑通

#### 原生实现同时担任四个角色

一个新算子的第一个实现应该是 PyTorch 原语的组合，因为这一份代码同时是：

1. **语义定义**：之后任何 kernel「对不对」，都拿它的输出比；
2. **回退**：任何平台、任何参数都能跑，选择表的表尾永远有它；
3. **Fake 实现**：原语在 [Fake 张量](# "tip: 只有形状、dtype、设备等元数据、不分配显存也不做计算的张量。torch.compile 抓图时用它推出每个算子输出的形状。")上能跑，编译时不断图；
4. **编译器的输入**：开编译时 Inductor 能把它和前后的算子融合。

SGLang v1.0.1 把这一条写成了硬性要求。它的统一算子契约 `BaseFusedOp` 里，每个实现来源对应一个 `forward_<backend>` 方法，其中只有 `forward_native` 是**必须写的**，文档称它是「其他所有实现都要与之比对的纯 torch 正确性参考」。

#### 之后按收益逐层下沉

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个新算子从原生实现开始：先交给编译器，不够快再手写并逐层下沉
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
    N -- "编译器生成的不够快：手写一个" --> E
    E -- "别的引擎也要、接口稳定了" --> D
    D -- "成为行业标准原语" --> V
```

**说明**：

- 从原生实现分出两条路。左边交给编译器，不写 kernel，开编译就有；右边手写 kernel，从引擎开始；
- 手写 kernel 这条路上，每往下一步，作用范围变大，改动要经过更多人、等更久才到用户手里；所以只在这一步的条件确实满足时才往下走；
- 每条边上的条件只是提示，完整的判据（与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属）在[《算子的放置判据》](/operator-placement-criteria.html)；每一步要过哪些关口，在[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)；
- 下沉之后原生实现不删：它继续当语义定义和回退。

#### 变体先看能不能用已有算子表达：Gemma 的 RMSNorm

Gemma 系列模型的 RMSNorm 和 Llama 的差一点：乘的是 `1 + w` 而不是 `w`，权重初始化为全 0。它要不要一个新算子、归哪一层？vLLM v0.35.0 的写法给出了答案。`ir.ops.rms_norm` 是一个仍走 vLLM IR 的老算子（IR 已弃用，不再收新算子），这里看的是 `GemmaRMSNorm` 怎样复用它：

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

1. **先问语义能不能用已有算子表达**：`x × (1 + w)` 就是权重换成 `1 + w` 的普通 RMSNorm。所以 [`forward_native` 先算出 `1 + w`](#gemma-w)，再调已有的 IR 算子 `rms_norm` / `fused_add_rms_norm`，不新增算子，也就不新增契约、不新增 kernel；
2. **[`forward_cuda` 直接调 `forward_native`](#gemma-cuda)**：不开编译时也走 IR 算子，但选到的和 Llama 不同：权重先转成了 fp32，和 bf16 的输入类型不一样，`vllm_c` 要求两者相同，不接，于是落到 `native`；开编译时和 Llama 的 RMSNorm 一样交给 Inductor；
3. **TP > 1 时的融合也不用另写**：`AllReduceFusionPass` 里有专门的 `AllReduceFusedAddGemmaRMSNormPattern`，模式里就是 `weight.float() + 1.0`，替换成同一个 FlashInfer 融合 kernel，只是把参数 `weight_bias` 设成 1.0；
4. **结论**：Gemma 的 RMSNorm 的定义归 vLLM 的模型层（引擎专属，`layernorm.py` 由 vLLM 维护），执行跟着 `rms_norm` 走，按配置落在框架（Inductor 或 ATen）或领域库（和 all-reduce 融合时）。和第三章第 2 节的 Llama 差一处：不开编译时，bf16 的 Llama 用引擎的 `_C` kernel，Gemma 用 ATen。

用小数字核对一下等价：Gemma 的权重初始值全 0，`1 + w` 全是 1。输入 `[1, 2, 3, 4]` 的平方均值是 7.5，除以 √7.5，得到 `[0.36523, 0.73047, 1.09375, 1.46094]`（bf16），和权重全 1 的 Llama RMSNorm 一样。

反过来，假如为 Gemma 单独写一个 `gemma_rms_norm` 的 CUDA kernel 放进 `csrc`：它要有自己的 schema、参考实现、容忍度测试，要在编译 pass 里再写一套融合模式，还要在 FlashInfer 那边找对应实现，而 Llama 的 RMSNorm 上做过的每一次优化都要在它身上再做一遍。**不新增算子，就是最便宜的归属**。

### 3. 性能承诺：写在契约层，用固定基准验收

#### 一份性能承诺要写明哪几项

「这个 kernel 比原来快 2 倍」不是承诺：没说在哪块卡、什么形状、和谁比。一份能验收的承诺要写明六项：

| 项 | 要写明什么 | 少了会怎样 |
|---|---|---|
| 硬件 | 指定型号（如 H100 SXM）与驱动、CUDA 版本 | 换一块卡，结论可能反过来 |
| 形状集合 | 来自真实模型的形状，含 decode 的小 batch | 只在大 batch 上快，线上用不到 |
| 数据类型 | bf16、fp16，必要时 fp8 | 没测的类型退化了也没人知道 |
| 正确性 | 和参考实现比，用契约里的容忍度 | 快是因为算错了 |
| 基线与阈值 | 相对哪个实现、慢多少算失败 | 每次都「差不多」，慢慢退化 |
| 执行方式 | 进 CI 或定期的回归任务，结果有人签字 | 只在提交那天跑过一次 |

Table: 一份可以验收的性能承诺要写明的六项

#### 现状：vLLM 的基准脚本有什么、缺什么

vLLM v0.35.0 的 `benchmarks/kernels/` 下有 96 个文件，其中内容最全的是 `ir/bench_ir_ops.py`。它是给 vLLM IR 的算子写的（IR 已弃用，RMSNorm 等老算子还在用），做法可以借鉴：对一个算子登记的全部实现，在同一组形状上逐个计时，再和参考实现比。

| 内容 | 脚本里的做法 |
|---|---|
| 比哪些实现 | 这个算子登记过、当前平台能用的全部 provider。H100 上的 `rms_norm` 是 `native`（PyTorch 原语，不编译时逐个调 ATen，框架层）和 `vllm_c`（vLLM 自己的 CUDA kernel，引擎专属层） |
| 形状 | token 数 {1, 2, 4, 16, 64, 256, 1024, 4096, 16384} × 隐藏维度 7 种（2048 到 16384，每个都注明来自哪个模型）× 数据类型 3 种（fp16、bf16、fp32），共 189 组 |
| 怎样计时 | 默认录成 CUDA Graph 重放 100 次取中位数，排除 CPU 启动开销 |
| 输出什么 | 每组形状各实现的微秒数和相对 `native` 的倍数；汇总几何平均、最好和最差的形状、更快和更慢的组数 |
| 记下什么环境 | GPU 型号、vLLM / PyTorch / CUDA / Triton 版本、git 提交号 |

Table: bench_ir_ops.py 比什么、怎样比（vLLM v0.35.0）

对照上面六项：

| 项 | 这份脚本里有没有 |
|---|---|
| 硬件 | 一半：记下跑在什么环境，不要求是哪一种 |
| 形状集合 | 有：189 组 |
| 数据类型 | 有：fp16、bf16、fp32 |
| 正确性 | 不在脚本里：由 `tests/kernels/ir/` 的 `test_impls` 用 `tolerances.py` 的 atol 1e-3、rtol 1.6e-2（bf16）去查 |
| 基线与阈值 | 一半：算出相对 `native` 的倍数，没有阈值，变慢也不会失败 |
| 执行方式 | 没有：`.buildkite` 和 `.github` 下没有任何地方引用 `benchmarks/kernels/`，靠人手动跑 |

Table: bench_ir_ops.py 离一份可以验收的承诺还差什么

还有一处差距写在脚本自己的注释里：基线用的是不编译的 `native`，而 vLLM 默认跑的是编译过的 `native`。一个新 kernel 比不编译的参考实现快 3 倍，不等于比线上在跑的那个快。

#### 把六项串成验收流程

以 RMSNorm 的一个新实现为例。绿色是 vLLM 的测试和 `bench_ir_ops.py` 已经有的，橙色虚线框是缺的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 RMSNorm 新实现的性能承诺验收流程，标出 vLLM 现在已有和缺少的环节
flowchart TB
    P["<b>触发：提交新实现</b><br/>• CI 或定期回归任务自动运行<br/>• 脚本现状：手动运行"]
    H["<b>固定硬件</b><br/>• H100 SXM，驱动与 CUDA 版本写进契约<br/>• 脚本现状：只记下跑在哪块卡上"]
    C{"数值在容忍度内？"}
    B["<b>固定形状集合上计时</b><br/>• 9 种 token 数 × 7 种隐藏维度 × 3 种数据类型<br/>• 共 189 组<br/>• CUDA Graph 重放 100 次取中位数"]
    G{"有形状退化超过阈值？"}
    F1["<b>打回：数值不对</b><br/>• bf16 容忍度：atol 1e-3、rtol 1.6e-2<br/>• 报出超差的元素和差值"]
    F2["<b>打回：性能退化</b><br/>• 报出退化的形状和比例"]
    OK["<b>验收通过</b><br/>• 新实现进选择表<br/>• 本次结果成为新的基线"]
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
- 一个数的例子：新实现的某个元素输出 1.8671875，参考实现 1.859375，差 0.0078125（bf16 在 1 到 2 之间的一个间距），小于允许的 1e-3 + 1.6e-2 × 1.859375 = 0.03075，过了数值这一关；接着在 189 组形状上计时，任何一组比基线慢出阈值都打回。阈值取多少，由契约写明；
- 承诺写在契约层，是因为只有契约层的东西（参考实现、容忍度、形状集合）对所有实现都相同：换一个实现，甚至换一个库，同一份承诺照样能验；
- 写在 kernel 实现里的承诺（launch 函数里「这个形状走这条分支」）没法对比、没法自动验收，也不随实现替换而保留；
- 基准怎样进入回归体系、退化怎样归因到具体实现，是[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)的内容。

> [!NOTE] Java 经验参照：JDK、公共库、应用框架与业务代码
>
> Java 后端工程师熟悉一个相似的分层：JDK 在最下面，Guava、Netty、Apache Commons 一类公共库在上面，Spring 一类应用框架再上面，最上面是业务代码。对得上的是两条：越往下依赖的人越多，改接口越难；依赖只能向下，公共库不能引用 Spring 的类，就像 FlashInfer 的 kernel 核心不包含 PyTorch 的头文件。
>
> 对不上的有三条：
>
> - Java 里大致越往下发版越慢（JDK 半年一版，业务代码天天发）。算子库不是：领域库 FlashInfer 约 1.5 周一版，比它上面的 PyTorch 快得多，也比引擎快；
> - JDK 是开源的，出了问题可以读源码、打补丁；cuBLAS、cuDNN 是闭源二进制，只能等厂商发版；
> - Maven 遇到两个模块要同一个库的不同版本，可以仲裁，也可以用 shading 改包名各带一份。Python 一个环境里只能有一个 `flashinfer-python`，vLLM v0.35.0（0.7.6.post1）和 SGLang v1.0.1（0.7.7）钉的不同，就装不进同一个环境。

### 4. 小结

- 三条组织边界交付的分别是：原生模型代码、算子契约加基准、C ABI 加 wheel 版本；
- 正确性和性能的承诺都签在契约层，由框架一方持有，用自动执行的测试与基准验收；
- 新算子从 PyTorch 原生实现开始，按收益逐层下沉，原生实现留下当语义定义和回退；能用已有算子表达的变体（Gemma 的 `1 + w`）不新增算子。

## 七、本文小结

1. **四层按作用范围划分**：硬件厂商库（一种硬件上的全部软件）、独立领域库（多个框架与引擎）、框架与编译器（一个框架上的全部模型）、引擎专属（一个引擎）。分层看 kernel 的接口由谁定义、给多大范围用，不看技术栈，也不看编在哪个 wheel。
2. **依赖只指向作用范围更大的层**：FlashInfer 的 kernel 核心通过 TVM FFI 导出，几千个源文件里只有两个包含 PyTorch 头文件。TE 的核心是 `extern "C"` 的 `nvte_*` 函数。框架只出现在薄薄的 Python 绑定里。
3. **工具链与分层正交**：每层都用 CUTLASS，版本从 2025-09 的提交到 v4.7.1 各不相同；编译期消费的工具链可以各钉各的，Triton、CuTe DSL 这类运行期消费的工具链一个环境只能有一个版本。谁维护定义决定层，谁生成代码只是工具链。
4. **kernel 语言按层分主次**（本文的归纳）：先查外部库有没有现成的；要写时，引擎的小算子用 Triton、热点用 CUTLASS 或 CuTe DSL，领域库集中在能榨干硬件的写法，训练框架和模型仓库默认只写 PyTorch 原语。再加一种要有理由。vLLM 同时用六种以上，是社区项目的结果，代价是 369 个 MoE 调优文件、多套预热和版本绑定。
5. **归属要按调用点和配置说**：给一次调用定层，问实际执行的 kernel 接口由谁定义、给多大范围用。同一个 RMSNorm，TP=2 融合成功时是 FlashInfer 的，没融合时由 Inductor 生成，不开编译时是 vLLM 自己的。认错了层，改的代码不生效，报的问题找错团队。
6. **厂商库和框架发版最慢**：NCCL 约 14 周、PyTorch 约 8 周、TE 约 4 周、两个引擎 2 周出头、FlashInfer 约 1.5 周。下层版本到引擎的延迟是沿途钉版本延迟之和，NCCL 2.30.7 发布 149 天后才第一次进 vLLM，到 v0.35.0 时已发布 186 天。一处修复合入引擎最晚 23 天到用户，合入 FlashInfer 38 天，PyTorch 127 天，NCCL 309 天。
7. **层间契约有四种形式**：精确的 wheel 版本、版本范围加运行时探测、C ABI、算子 schema 与 Python API。厂商库版本由框架用 `==` 拥有，领域库只能在运行时探测；把 NCCL 下限写进 FlashInfer 的安装依赖，pip 会把 `torch` 换成 CPU 版。契约越松越要靠测试补。
8. **承诺签在契约层**：正确性基准是 PyTorch 原生实现，性能承诺是契约层上固定硬件、固定形状、带阈值、自动执行的基准；vLLM 的 `bench_ir_ops.py` 有形状集合和各实现的对比，但没有阈值、不进 CI，还不是承诺。

**落地顺序**：

1. 遇到一个算子的问题，先定层：用 `VLLM_LOGGING_LEVEL=DEBUG` 的日志（`Replaced N patterns`、`Selected implementations: …`）确认这次调用实际跑的是哪个包的代码；
2. 修复写在出错的那一层，按第四章第 3 节的表估算多久能到用户手里；等不及就在离用户最近的一层止血（关掉对应的 pass 或换 provider）；
3. 新增一个算子前，先看语义能不能用已有算子表达；不能，就从 PyTorch 原生实现开始，按收益逐层下沉；
4. 给下层的依赖写约束时，只约束自己拥有的那一层：厂商库的版本留给框架，自己需要的下限在运行时检查。

## 八、自测

1. vLLM v0.35.0、两块 H100、TP=2、默认配置下做 decode，`post_attention_layernorm` 这次 RMSNorm 实际由哪一层的代码执行？改成 `--enforce-eager` 呢？

   <details markdown="1"><summary>答案</summary>
   编译时若 `AllReduceFusionPass` 已启用，且编译区间上界不超过融合上限，匹配的 o_proj 后 all-reduce 与带残差 RMSNorm 一起换成 FlashInfer 的 `allreduce_fusion`（独立领域库）；否则 RMSNorm 由 Inductor 生成。`--enforce-eager` 时不编译，这个 pass 不存在，all-reduce 仍由 FlashInfer 的 `allreduce_fusion` 做（只做 all-reduce 的模式，独立领域库），RMSNorm 由 `vllm_c` provider 调 `torch.ops._C.fused_add_rms_norm`，在引擎专属层。
   </details>

2. 一个推理引擎团队打算用 Helion 写一个新的激活融合 kernel，仓库里现在只有 CUTLASS C++ 和 Triton。决定之前要先问哪几件事？

   <details markdown="1"><summary>答案</summary>
   先问要不要写：外部库有没有现成的，PyTorch 原语交给编译器够不够快。确实要写，再问已有的 Triton 能不能写：激活融合是逐元素计算，正是 Triton 管的那一类，多数情况不需要第三种语言。仍想用 Helion，要有明确的理由（例如在一两个 kernel 上实测过收益），并接受它带来的东西：每个算子一组调优配置、登记与查找配置的代码、对 Helion 版本的依赖、会用它的人。
   </details>

3. vLLM v0.35.0 默认装上的 NCCL 是哪个版本？它经过了哪几次钉版本？

   <details markdown="1"><summary>答案</summary>
   2.30.7（tag 在 2026-06-04）。PyTorch 2.14.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.30.7` 钉住它（08-27，相隔 84 天）；vLLM 从 v0.33.0（10-31，再隔 65 天）起用 `torch==2.14.0` 钉住这个 PyTorch，v0.35.0（12-07）没有换。vLLM v0.35.0 发版时这个 NCCL 已经发布 186 天。
   </details>

4. FlashInfer 的 MoE 专家并行后端 `nccl_ep` 在 Blackwell 上要求 NCCL ≥ 2.30.7，为什么它不在 `requirements.txt` 里写 `nvidia-nccl-cu13>=2.30.7`？

   <details markdown="1"><summary>答案</summary>
   因为 `torch` 的 CUDA 13 wheel 把 NCCL 钉成精确版本（PyTorch 2.13.0 是 `==2.29.7`），再加一个 `>=2.30.7` 的下限会让依赖无解，pip 会去换 `torch` 的版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限放到运行时检查。
   </details>

5. 一个 vLLM 进程里，vLLM 的扩展按 CUTLASS v4.7.1 编译，FlashInfer 按 CUTLASS 的另一个提交编译，会冲突吗？两者若要求不同版本的 `nvidia-cutlass-dsl` 呢？

   <details markdown="1"><summary>答案</summary>
   CUTLASS 不冲突：它是只有头文件的模板库，在各自的编译单元里展开、编进各自的 `.so`，运行时没有一个需要加载的「CUTLASS 库」。`nvidia-cutlass-dsl` 会冲突：它是运行时生成 kernel 的 Python 包，一个环境只能装一个版本，所以 vLLM v0.35.0 与 SGLang v1.0.1 都钉 4.8.0。
   </details>

6. 没装 Triton 的环境里，Megatron-LM 的 `swiglu` 会退到 `torch.compile` 生成的 kernel，这时它属于框架与编译器层吗？

   <details markdown="1"><summary>答案</summary>
   不属于，它属于引擎专属层。函数定义在 `megatron/core/fusions/fused_bias_swiglu.py`，由 Megatron-LM 维护、随 Megatron-LM 发版；`@jit_fuser` 在 PyTorch ≥ 2.2 时等于 `torch.compile`，只决定代码由谁生成。层由谁维护定义决定，生成方式属于与分层正交的工具链。
   </details>

7. vLLM v0.35.0 的 `bench_ir_ops.py` 把 RMSNorm 的各个实现放在 189 组形状上计时，算出相对参考实现的倍数。要让它成为 kernel 团队对框架团队的性能承诺，至少还缺哪三项？

   <details markdown="1"><summary>答案</summary>
   缺指定的硬件（现在只记录跑在什么环境）、退化阈值（现在变慢了也不会失败）、自动执行（`.buildkite` 与 `.github` 都不引用它，要手动跑）。另外它的基线是不编译的 `native`，线上默认跑的是编译过的，应当拿后者当基线。
   </details>

8. kernel 团队交来一个 SiluAndMul 的新 kernel，在 fp32 里连乘、最后只舍入一次，结果比 `forward_native` 更接近精确值，但 vLLM 的测试不通过。是测试错了吗？

   <details markdown="1"><summary>答案</summary>
   不是。测试查的是契约：和参考实现 `forward_native` 一致，SiluAndMul 的容忍度是 atol 0、rtol 0。参考实现先把 `silu(gate)` 舍入成 bf16 再乘，舍入两次：前一半 4、后一半 3 时得 11.75，只舍入一次得 11.8125，差 0.0625。要么 kernel 改成同样舍入两次，要么先和引擎团队改契约（参考实现或容忍度），不能只改一边。
   </details>

9. 一个 kernel 团队在 vLLM v0.35.0 的 `csrc` 里把 `fused_add_rms_norm` 优化快了一倍，用两块 H100、TP=2、默认配置、batch 64 测端到端性能，数字没变。为什么？怎么确认、怎么测到自己的 kernel？

   <details markdown="1"><summary>答案</summary>
   这个配置下有 64 处带残差和 1 处无残差的潜在匹配点。pass 启用且 batch 64 所在编译区间的上界不超过融合上限时，匹配到的节点走 FlashInfer，未匹配的 RMSNorm 仍由 Inductor 生成。用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，日志里有 `Flashinfer max size: 64 MB, Maximal number of tokens used by Flashinfer Allreduce Fusion: 8192` 和 `Replaced N patterns`。要测自己的 kernel，加 `--enforce-eager`（不编译，走 `vllm_c` provider），只用 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'` 关掉这个 pass 不够：编译还开着，RMSNorm 由 Inductor 生成，仍然测不到 `csrc` 里的 kernel。
   </details>

[^q0]: 四层，按作用范围从大到小：硬件厂商库（cuBLAS、cuDNN、NCCL，NVIDIA 维护，NCCL 约 14 周一个小版本，二进制交付）；独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE，领域团队或社区维护，FlashInfer 约 1.5 周、TE 约 4 周一版，自己的 wheel 或被上层按 commit 编进二进制）；框架与编译器（PyTorch 的 ATen、SDPA、FlexAttention、Inductor，PyTorch 团队维护，约 8 周一版）；引擎专属（vLLM 的 `csrc`、SGLang 的 `sglang-kernel`、Megatron-LM 的 `fusions`，随引擎 2 周出头一版）。写 kernel 的工具链（CUTLASS、Triton、CuTe DSL）与分层正交。依赖只指向作用范围更大的层。契约按边界签成不同形式：厂商库与框架之间是 C ABI 加精确的 wheel 版本（PyTorch 2.14.0 钉 `nvidia-nccl-cu13==2.30.7`）；领域库与上层之间是 Python API 加版本约束（vLLM 钉 `flashinfer-python==0.7.6.post1`，Megatron-LM 用 142 处 `is_te_min_version` 探测）；框架与引擎之间是精确的 `torch==` 加算子 schema 与 stable ABI 审计。正确性与性能的承诺签在算子契约这一层。详见[第二章](#二四层与正交的工具链)、[第四章](#四各层的维护者与发版节奏)、[第五章](#五层间的契约签成什么形式)。

[^q1]: 推理表（vLLM v0.35.0，H100，默认 `-O2`，TP=2，融合 pass 已启用且编译区间上界不超过融合上限）：投影的 cuBLAS、logits 汇集的 NCCL 属厂商库（NVIDIA）；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；嵌入的 ATen kernel、Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 都换成 vLLM 自己的 kernel，all-reduce 仍由 FlashInfer 做，只是不再和 RMSNorm 融合；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、激活、损失、优化器都在框架层，投影与通信在厂商层，attention 由框架调 cuDNN 或自带的 FlashAttention；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，SwiGLU 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。详见[第三章](#三逐算子归属一步-decode-与一步训练)。

[^q2]: 写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收。不写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.35.0 的 `bench_ir_ops.py` 已有各实现的对比和 189 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。详见[第六章](#六组织边界正确性与性能的承诺签在哪一层)。

[^q3]: NCCL 2.30.7，tag 在 2026-06-04。它经过两次钉版本才到 vLLM：PyTorch 2.14.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.30.7` 钉住它（2026-08-27，隔 84 天），vLLM v0.33.0 第一次用 `torch==2.14.0` 钉住这个 PyTorch（2026-10-31，再隔 65 天），v0.35.0（2026-12-07）仍是这一版。v0.35.0 发版时它已发布 186 天，其间 NCCL 又发了 2.31.2、2.32.3、2.32.6、2.32.7。想绕过这条链，可以用 `VLLM_NCCL_SO_PATH` 让 vLLM 的 pynccl 加载别的 `libnccl.so`，兼容性由部署者负责。详见[第四章](#四各层的维护者与发版节奏)。

[^q4]: 因为 `torch` 的 CUDA 13 wheel 已经把 NCCL 钉成精确版本（PyTorch 2.13.0 是 `==2.29.7`），FlashInfer 再写 `>=2.30.7` 会让依赖无解，pip 会改装别的 `torch` 版本，在 aarch64 上甚至退到只有 CPU 的 torch 2.10.0。所以 FlashInfer 让 `torch` 提供 `libnccl`，把下限检查放到运行时（`flashinfer/moe_ep/core/validation/common.py`）：只在 `nccl_ep` 后端、compute capability ≥ 10.0 时比较，低于 2.30.7 抛 `MoEEpConfigError`，并提示用 `pip install --no-deps` 单独升级 NCCL。在装了 `torch` 的环境里，厂商库的版本由框架这一层拥有，领域库只能在运行时探测。详见[第五章第 2 节](#2-厂商库与框架精确的-wheel-版本)。

[^q5]: 因为 PyTorch 原生实现一份代码同时承担四个角色：语义定义（之后任何 kernel 都拿它的输出比对）、回退（任何平台、任何参数都能跑）、Fake 实现（编译时不断图）、编译器的输入（开编译时 Inductor 能把它和前后算子融合）。SGLang v1.0.1 的 `BaseFusedOp` 把 `forward_native` 标为必须实现的正确性参考，vLLM 的 `CustomOp` 同样以 `forward_native` 打底。之后按收益逐层下沉：编译器融合后仍不够快，才写引擎 kernel，别的引擎也要、接口稳定了才进领域库；下沉后原生实现不删。详见[第六章第 2 节](#2-正确性基准先用-pytorch-原生实现跑通)。
