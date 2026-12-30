---
layout: post
title: 算子开发：从一个 kernel 到接进训练与推理引擎（总纲）
subtitle: "Operator Development: From One Kernel to an Operator Inside Training and Inference Engines"
date: 2026-09-02
tags: [Operator, Kernel, PyTorch, vLLM, Quantization, Attention, MoE, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：本系列的源码引用基于 vLLM v0.35.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0 和 torchtitan v0.5.0（都晚于本文日期）。vLLM IR（`vllm/ir/`）在 v0.35.0 里仍在使用，但上游已在 [PR #63371](https://github.com/vllm-project/vllm/pull/63371) 把它标为弃用，文档写明不要再往里加新算子；本系列只讲它的思想，不讲它的实现细节。

## 内容简介

《算子开发：从一个 kernel 到接进训练与推理引擎》面向**要自己实现算子的工程师**：写 kernel 的人、读 vLLM 或 PyTorch 源码的人、给一块新硬件做适配的人。它排在 [AI-Infra 学习地图](/ai-infra-learning-roadmap.html)的引擎层，在[《GPU Kernel 工程》](/gpu-kernel-engineering.html)和[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)之后。

读完这个系列，读者应该能做到三件事：

1. 拿到任何一类算子的需求（一个归一化、一种低比特格式的线性层、一种 LoRA kernel、一个 attention 后端、一个线性注意力层、一个 MoE 层、一种通信或采样实现、一个带反向的训练算子、一个融合优化器、一种 FP8 训练的缩放方式），知道要写哪些东西、各写在哪里，并把它接进引擎；
2. 说得出这类算子现有的几种实现各是怎么做的；
3. 知道什么情况下选哪一种实现方式。

它回答的问题是：

> **手里有一个算得又对又快的 kernel，离「模型跑起来时真的调到它」还差哪些东西？为什么 RMSNorm 差的东西很少，低比特线性层要多做一步权重重排，attention 后端要连 KV cache 的布局一起交，MoE 层要拆成几段再拼？[^q0]**

[《GPU Kernel 工程》](/gpu-kernel-engineering.html)讲了 kernel 的内层循环怎么写：访存、规约、GEMM、Tensor Core、FlashAttention、量化与融合。这个系列不重讲内层循环，讲 kernel 之外的那些工作。这些工作每类算子都不一样，量也不小：

| 算子 | kernel 之外还要做的事 |
|---|---|
| RMSNorm | 定契约（公式与容忍度）、注册成 PyTorch 算子、给编译器一个形状推导、按平台接进模型层、测试、打包 |
| 低比特线性层 | 上面这些，再加：读懂权重格式，加载后把权重重排成 kernel 要的布局，声明自己能处理哪些格式和硬件 |
| LoRA 线性层 | 再加：启动时为每个带 LoRA 的层按 `max_loras` 个槽位、`max_lora_rank` 的宽度分配 adapter 权重，adapter 用到时拷进空槽位<br/>每步按这批请求的 adapter 建「行 → 槽位」编号表，kernel 照表取权重，同一批里各行乘不同的 A、B<br/>基座那一半可以是任何一种低比特实现 |
| attention 后端 | 再加：对 KV cache 的布局和块大小提要求，每步把新的 K、V 写进去再读出来，每步把公共元数据加工成 kernel 要的元数据，声明 CUDA Graph 能支持到哪一级 |
| 线性注意力与 SSM | 再加：一份定长、每步原地改写的递推状态，和 KV cache 共用一个块池<br/>prefill 用按块扫描、decode 用单步更新两套 kernel，读写同一个状态槽位<br/>prefix caching 和投机解码要回到过去的状态，只能提前另存快照 |
| MoE 层 | 再加：路由、分发、专家计算、合并四段各自的接口，跨卡时还有通信<br/>每一段各有几种做法，要能互相拼<br/>按 GPU 型号调好的分块参数 |
| 通信算子（all-reduce，及拆成 reduce-scatter、all-gather 后与 GEMM 的重叠） | 再加：每个实现一个「这个输入我接不接」的判断<br/>所有候选启动时建好，调用时按固定顺序逐个问<br/>拆成 reduce-scatter 与 all-gather 后，GEMM 按同样的边界分块，算完一块传一块 |
| 采样 | 再加：每步按这一批请求的采样参数判断能不能走融合采样<br/>采样之前 logits processor 与结构化输出的 bitmask 改写 logits<br/>有草稿 token 的步换成投机解码的拒绝采样 |
| 带反向的训练算子 | 再加：反向怎么算、为反向保存哪些张量、重计算时能不能原样重放 |
| 融合优化器 | 再加：跨步的状态（每个参数一份 `exp_avg`、`exp_avg_sq`）存在哪里、谁在什么时候更新、怎样进 checkpoint；几种实现读写同一份状态，差在一步拆成几次算子调用 |
| FP8 训练算子 | 再加：缩放系数从哪来。delayed scaling 用历史的 amax 定 scale，带跨步状态，要回答存在哪、谁更新、怎样进 checkpoint、重计算和多卡时怎么办；current、按块、MXFP8 三种每步自己算 scale，不带状态，按块的两种要从高精度输入量化行、列两份 |

表：各类算子在 kernel 之外还要做的事

### 锚点：一步 decode 里碰到的算子

全系列用一步推理作为锚点。以 Llama 3 8B 为例，一步 decode 里每层 decoder 按顺序调用下面这些算子，层外还有通信和采样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：Llama 3 8B 一步 decode 里按调用顺序碰到的算子，以及各自绑定的东西
flowchart TB
    subgraph LAYER["一层 decoder（共 32 层）"]
        direction TB
        N1["<b>RMSNorm（input_layernorm）</b><br/>• 先把上一层留下的残差加回来，再对一行 4096 个数做归一化，加法和归一化融合成一个 kernel<br/>• 不绑任何状态"]
        N2["<b>qkv_proj（线性层）</b><br/>• 矩阵乘<br/>• 绑权重在显存里的布局：量化模型里权重是 4 bit 或 8 bit，加载后按选中的 kernel 重排"]
        N3["<b>RoPE</b><br/>• 按位置旋转 q、k<br/>• 不绑任何状态"]
        N4["<b>attention</b><br/>• 把本步的 K、V 写进 KV cache，再读全部历史算注意力<br/>• 绑 KV cache 的布局和每步的元数据"]
        N5["<b>o_proj（线性层）</b><br/>• 同 qkv_proj"]
        N6["<b>RMSNorm（post_attention_layernorm）</b><br/>• 先把 attention 前的残差加回来，再归一化；加完的和留作新的残差<br/>• 不绑任何状态"]
        N7["<b>gate_up_proj（线性层）</b><br/>• 同 qkv_proj"]
        N8["<b>SiluAndMul（激活）</b><br/>• silu(gate) × up<br/>• 不绑任何状态"]
        N9["<b>down_proj（线性层）</b><br/>• 同 qkv_proj"]
        N1 --> N2 --> N3 --> N4 --> N5 --> N6 --> N7 --> N8 --> N9
        N1 -- "残差" --> N6
    end
    X1["<b>all-reduce</b><br/>• 张量并行时，o_proj 和 down_proj 算完后各卡求和，嵌入层查完也有一次<br/>• 绑本步的消息大小"]
    X2["<b>采样</b><br/>• 从 logits 里按 temperature、top-k、top-p 抽下一个 token<br/>• 绑本步这一批请求的采样参数"]
    X3["<b>MoE 层</b><br/>• MoE 模型里它取代 gate_up_proj 到 down_proj 这一段<br/>• 绑专家权重的布局、跨卡通信方式和本步的 token 数"]
    X4["<b>LoRA</b><br/>• 请求挂了 adapter 时，每个线性层旁多一条低秩支路 s·(xA)B<br/>• 绑每个请求各自的 adapter：构造时分配槽位，每步按请求编号取"]
    X5["<b>线性注意力层（如 Gated DeltaNet）</b><br/>• 混合模型里它取代一部分 attention 层：Qwen3-Next 每 4 层里有 3 层<br/>• 绑一份定长、每步原地改写的递推状态"]
    LAYER -- "多卡时" --> X1
    LAYER -- "最后一层之后" --> X2
    LAYER -. "换成 MoE 模型" .-> X3
    LAYER -. "请求挂 LoRA 时" .-> X4
    LAYER -. "换成混合模型" .-> X5
```

**说明**：

- 模型代码里这些算子各是一行调用（`vllm/model_executor/models/llama.py` 的 `LlamaAttention.forward` 和 `LlamaMLP.forward`），看上去没有区别；
- 残差连接没有单独的加法算子：`LlamaDecoderLayer.forward` 把残差传给两个 RMSNorm，由 `fused_add_rms_norm` 一个 kernel 先加后归一化，并返回加完的和作为新的残差；第二个 RMSNorm 留下的残差交给下一层的第一个 RMSNorm，最后一层之后由模型末尾的 RMSNorm 加上。第 1 层没有上一层的残差，第一个 RMSNorm 只做归一化；
- 区别在每个方框的最后一行：这个算子的实现**绑了什么**。RMSNorm 的输出只由这一次的输入决定；线性层的 kernel 要求权重按它规定的方式排好；attention 的 kernel 要读一块跨步存在、由别的调用写好的显存；all-reduce 用哪种做法取决于这一步消息有多大，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB；
- 虚线连着的三个方框不在 Llama 3 8B 的这一步里：换成 MoE 模型、请求挂了 LoRA、换成混合模型时，各换掉或加上一块；
- 训练时同样是这些算子，每个都要再配一个反向，另外多出优化器；线性层用 FP8 做矩阵乘时，还要定缩放系数从哪来。

### 这些算子为什么不能用同一套办法接

一个算子绑了什么，就决定了「用哪个实现」这件事最早和最晚能在什么时候定下来：

- **候选实现各要一份互不兼容的持久布局的，最晚在加载或构造时定**。权重一旦按某个 kernel 的布局重排，KV cache 一旦按某个后端的要求分配，运行中就不能换实现。两个 kernel 读同一份布局时可以在运行中切换，低比特线性层和 MoE 里各有一例；
- **绑本步属性的，最早到调用时才能定**。消息多大、这一批里有没有带 seed 的请求、MoE 这一步有多少 token，调用之前不知道；
- **什么都不绑的，哪个时间点定都行**。RMSNorm 可以在构造模型时定，也可以推迟到编译时。

vLLM v0.35.0 和 PyTorch v2.14.0 里的各套选择机制，正好落在这三种情况上：

| 算子 | 绑什么 | 什么时候定 | 选实现的机制 | 哪一篇讲 |
|---|---|---|---|---|
| RMSNorm、激活、RoPE | 不绑 | 构造模型层时 | `CustomOp`：一个平台一个 `forward_*` 方法，构造时选一个存起来<br/>开编译时默认整类停用，走原语写的 `forward_native`<br/>RMSNorm 的 `forward_native` 里还有已弃用的 vLLM IR 优先级表 | [《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)<br/>[《算子的实现路线》](/operator-implementation-routes.html) |
| 低比特线性层 | 各 kernel 互不兼容的权重布局 | 构造层时选 kernel，权重加载后按它重排 | `kernels/linear/__init__.py` 里按格式分的 9 张候选表，从前往后取第一个能用的 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| LoRA 线性层 | 每个请求各自的 adapter（槽位里的 A、B）；本步每行该用哪个 adapter | 构造带 LoRA 的层时分配槽位，adapter 用到时拷进空槽位<br/>kernel 在构造 LoRA 管理器时按平台定一次<br/>编号表每步重建 | 没有候选表：`punica_selector.py` 的 `get_punica_wrapper` 导入平台类 `get_punica_wrapper()` 给出的 `PunicaWrapper`，一个平台一种实现（CUDA、ROCm 上是两个 Triton kernel：shrink、expand）<br/>每步 `LoRAKernelMeta.prepare_tensors` 把各行的槽位号排序、计数，kernel 照表取权重 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html) |
| attention | 各后端互不兼容的 KV cache 布局与块大小、每步的元数据 | 构造 attention 层时选后端类；KV cache 随后按各层后端提的要求分配一次 | `v1/attention/selector.py` 的 `get_attn_backend`：平台给优先级表，后端自己检查配置，取排位最靠前的合格者<br/>KV cache 是全模型共用的一块缓冲区，各层取视图；后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html) |
| 线性注意力与 SSM | 定长、每步原地改写的递推状态（conv_state、ssm_state）、每步的元数据 | 层类型定了，后端就定了<br/>kernel 在构造层时按平台和开关定<br/>状态随 KV cache 在启动时分配 | `MambaAttentionBackendEnum`：层的 `mamba_type` 一对一取后端类，没有优先级表<br/>层的构造函数里按平台和 `--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend` 选 kernel，有 Triton 写的通用实现兜底 | [《线性注意力与 SSM：带定长递推状态的算子》](/linear-attention-and-ssm-operators.html) |
| MoE 层 | 各专家实现互不兼容的专家权重布局、跨卡通信方式 | 构造时选专家实现，权重加载后按它转换、拼装 | `fused_moe/oracle/` 按量化格式分的 9 个文件，逐个候选问 `is_supported_config` | [《MoE 层（下）：选择、调参与接入》](/moe-layer-operators-selection-and-integration.html) |
| ^^ | 本步的 token 数 | 每步 | 专家实现的 `apply` 开头按 token 数查分块参数；`fused_moe/configs/` 下 369 个调优 JSON，取最近的键 | ^^ |
| all-reduce | 本步消息的大小 | 启动时建候选，每次调用选 | `CudaCommunicator.all_reduce` 里按固定顺序逐个问各候选的 `should_*`，第一个答应的执行，最后落到 pynccl | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html) |
| reduce-scatter、all-gather 与 GEMM 的重叠 | 本步的 token 数 | 以 `GemmRsAr` 为例：启动时探测一次（`maybe_init_gemm_rs_ar`），构造模型时每个投影层检查一次（`can_run`），每次调用只看 token 数（`should_run`） | 没有统一的判断链：写了序列并行的模型在前向里自己选，例如 `GemmRsAr` 的 `should_run` 不答应时走「GEMM + `sp_reduce_scatter`」；门槛都是「token 数够多才融合」 | ^^ |
| 采样 | 本步这一批请求的采样参数；这一步有没有草稿 token | 启动时探测，每步判断 | `v1/worker/gpu/sample/sampler.py` 的 `Sampler.sample`：四个条件任一成立，这一批就不用融合采样 kernel，改走「过滤 + Gumbel」的分步采样<br/>更外一层 `GPUModelRunner.sample`：这一批只要有一个请求带草稿 token，整批交给 `RejectionSampler` | [《采样算子——每步按请求选实现》](/sampling-operators.html) |
| 带反向的训练算子 | autograd 图里为反向保存的张量 | 每次前向时建图 | PyTorch 的五种写法：原语自动求导、`derivatives.yaml`、`torch.autograd.Function`、`custom_op` 的 `register_autograd`、前向反向各一个手写融合 kernel | [《带反向的算子》](/operators-with-backward.html) |
| 优化器 | 不绑：PyTorch 的三种实现读写同一份状态；Megatron-LM 按装了哪些库探测 | 构造优化器时传参；Megatron-LM 在导入时按装了哪些库定 | `torch.optim.AdamW` 的 for-loop、foreach、fused 三种实现<br/>Megatron-LM 在 Transformer Engine、Apex、PyTorch 之间回退 | [《融合优化器》](/fused-optimizer-operators.html) |
| FP8 训练的线性层 | delayed scaling：跨步的 amax 历史与 scale<br/>current、按块、MXFP8：不绑跨步状态 | 进 `autocast` 时按传入的 recipe 定；delayed 的状态第一次在 FP8 上下文里前向时创建，每步结束时更新 | Transformer Engine 的 `te.autocast(recipe=…)`，换 recipe 不用改模块；不传时 SM 10.x 上用 MXFP8，SM 12.0 及以上用 current，其余用 delayed<br/>Megatron-LM 的 `--fp8-recipe`（默认 `delayed`）经 `get_fp8_recipe` 变成 TE 的 recipe | [《FP8 训练算子：缩放系数从哪来》](/fp8-training-operators.html) |

表：各类算子绑什么、什么时候定、由哪套机制选实现（推理侧 vLLM v0.35.0，训练侧 PyTorch v2.14.0、Transformer Engine v2.22.0）

**说明**：

- 这么多套机制同时存在，是因为各类算子绑的东西不同，能做决定的时间点就不同。读源码时先问「它绑了什么」，再去找对应的那一套；
- 采样的四个条件是：这一批没有任何请求开 top-k 或 top-p；有请求要返回处理后的 logprobs；有请求的 temperature 是 0（贪心）；有请求显式带了 `seed`。分步采样的 Gumbel kernel 用（seed，位置，token 编号）散列出噪声，所以能按请求复现；融合采样 kernel 的随机数不受每请求的 seed 控制；
- 开了 CUDA Graph 时，图内的每步选择（all-reduce、MoE 的查表）只在捕获每张图时走一遍，「每步定」变成「每个捕获尺寸定一次」；采样在图外，每步都判断；
- 表里只列各类算子。[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#1-各套机制的结果存在哪)的附录按什么时候定分成三张表，共十七行（分两次定的 LoRA、线性注意力与 SSM、MoE 各占两行）：本表里的各类算子，加上已弃用的 vLLM IR 优先级表、编译期的融合 pass（绑图里相邻的算子模式，编译时定），以及 PyTorch 与 Megatron-LM 的优化器选择各占一行；另有两套不选 kernel 的机制单列，`PluggableLayer` 让树外的硬件插件把**整个层的类**换掉，`vllm/models/` 下按硬件分开的模型目录换的是**整个模型的实现**。

## 缩写

本系列常用的缩写：GEMM（通用矩阵乘）、MoE（混合专家）、LoRA（低秩适配，在冻结的权重旁加两个小矩阵）、SSM（状态空间模型）、GDN（Gated DeltaNet，一种线性注意力）、RoPE（旋转位置编码）、TP（张量并行）、EP（专家并行）、ABI（应用二进制接口）、JIT / AOT（运行时编译 / 提前编译）、OOT（out-of-tree，树外，指不在主仓库里的硬件插件）、TE（Transformer Engine，NVIDIA 的 Transformer 训练算子库）。各篇第一次用到时给出解释。

## 为什么写这个系列？

### kernel 写完之后的那段路没有人讲

讲 kernel 的材料到「这个函数算得又对又快」为止，讲推理引擎的材料从「引擎调用某个后端」开始。中间这段路：注册、形状推导、权重重排、状态布局、能力声明、被选中、测试、打包，散在各个仓库的源码和 PR 讨论里。一个会写 CUDA 的工程师第一次想给 vLLM 加一个量化 kernel，要读的不是 kernel 代码，而是 `kernels/linear/` 下的基类、候选表和权重处理。

### 每类算子的接法不同，而且有原因

读 vLLM 源码的人常有的困惑是「为什么选一个实现有这么多套写法」。上一节的表给出了原因：绑的东西不同。这个系列按这个原因分篇，一类算子一篇（MoE 层分上下两篇），由浅入深。

### 一个算子通常不止一个实现

同一个 RMSNorm，可以用 PyTorch 原语拼、手写 CUDA、调外部库，还要决定怎样和前后的算子融合；同一个 4 bit 线性层，vLLM 在 CUDA 上排了七个候选。写新实现的人要先知道已有的几种是怎么做的、各在什么条件下占优，才知道自己该写哪一种、写了之后排在哪里。

## 适合哪些读者？

### 写 kernel、想让它进引擎的工程师

已经会写 CUDA 或 Triton，想知道 kernel 之外还要交什么、vLLM 和 PyTorch 各要求什么。

### 读引擎源码、被多套机制绕住的工程师

想弄清 `CustomOp`、线性层的候选表、LoRA 的 `PunicaWrapper`、attention 后端、线性注意力层的后端枚举、MoE 的 oracle 各管什么，为什么不合成一套。

### 给新硬件做适配的工程师

要在一块新卡上把模型跑起来，需要知道每类算子最少要实现哪些接口，哪些可以先用回退。

## 系列的整体主线

[《算子的实现路线》](/operator-implementation-routes.html)先讲一个算子的 kernel 从哪来、怎样和前后的算子融合：后面每一类算子「现有几种实现」都用它的词汇。之后的组织轴是**算子绑的东西从少到多**：先是什么都不绑的小算子，再是绑权重布局或请求的线性层、绑跨步状态的序列算子、几样都绑的整层算子，然后是每步才能定的算子和训练侧的算子。各类都讲完后，再讲选完怎么查、多个实现怎么选。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本系列主线：先讲实现路线，再按算子绑的东西由少到多分篇，最后讲排障与选择
flowchart TB
    subgraph P1["第一部分：实现路线与无状态小算子"]
        direction TB
        N01["<b>01《算子的实现路线》</b><br/>• 三条路线：原语组合、直接手写、调外部库<br/>• 三种融合办法：编译器、按模式替换、模型代码里直接调<br/>• 手写的技术栈怎么写；手写的 kernel 怎样让 Python 调到<br/>• 一段计算走哪条"]
        N02["<b>02《无状态小算子——RMSNorm、激活与 RoPE》</b><br/>• 什么都不绑：算什么、最小实现、现有实现、怎么选<br/>• 注册成 PyTorch 算子、用 CustomOp 接进 vLLM、测试<br/>• 别的算子多交什么"]
        N01 -- "用在最简单的一类上" --> N02
    end
    subgraph P2["第二部分：绑布局或请求的线性层"]
        direction TB
        N03["<b>03《低比特线性层》</b><br/>• 绑权重布局：布局、重排函数、kernel 是一套<br/>• 九张候选表，构造时选、加载后重排<br/>• 部署者按访存或算力受限、GPU 代际选格式"]
        N04["<b>04《LoRA：按请求挂不同 adapter 的线性层》</b><br/>• 绑每个请求的 adapter：槽位构造时分配，编号表每步重建<br/>• SGMV、BGMV 与 vLLM 的 shrink、expand 两个 Triton kernel<br/>• 一个平台一个 PunicaWrapper，没有候选表"]
        N03 -- "基座不变，旁边加一条按请求选权重的支路" --> N04
    end
    subgraph P3["第三部分：绑跨步状态的序列算子"]
        direction TB
        N05["<b>05《attention 后端与 KV cache》</b><br/>• 绑随序列增长的 KV cache：布局、写入、读取、元数据一起交<br/>• 一个后端的三个类，优先级表，CUDA Graph 的约束<br/>• FP8 KV cache、滑动窗口与 prefix caching"]
        N06["<b>06《线性注意力与 SSM：带定长递推状态的算子》</b><br/>• 绑定长、每步原地改写的递推状态<br/>• prefill 按块扫描、decode 单步更新，两套 kernel<br/>• 层类型定后端；状态和 KV cache 共用块池，回到过去靠快照"]
        N05 -- "状态不随序列增长，改成原地改写" --> N06
    end
    subgraph P4["第四部分：整层算子 MoE"]
        direction TB
        N07["<b>07《MoE 层（上）：算什么、怎样分段、现有实现》</b><br/>• 按专家排序，一次启动做完所有专家的矩阵乘<br/>• 路由、prepare、专家计算、finalize 四段，相邻两段靠什么对上<br/>• 现有专家实现差在哪"]
        N08["<b>08《MoE 层（下）：选择、调参与接入》</b><br/>• 决定拆成两次：构造时选专家实现，每步按 token 数查分块参数<br/>• 常见部署选到谁；共享专家与合并的重叠<br/>• 加一种专家实现、组合测试"]
        N07 -- "每段各有几种做法，怎样选" --> N08
    end
    subgraph P5["第五部分：每步才定的算子"]
        direction TB
        N09["<b>09《通信算子——all-reduce 及其与计算的重叠》</b><br/>• 绑本次消息的大小：候选常驻，每次调用逐个问<br/>• 开编译时与 RMSNorm 融成一个 kernel<br/>• 拆成 reduce-scatter 与 all-gather，与 GEMM 重叠"]
        N10["<b>10《采样算子——每步按请求选实现》</b><br/>• 绑这一批的采样参数：融合采样还是分步采样<br/>• logits processor 与结构化输出的 bitmask<br/>• 投机解码的拒绝采样"]
        N09 -- "同样每步定，依据换成这一批请求" --> N10
    end
    subgraph P6["第六部分：训练侧的算子"]
        direction TB
        N11["<b>11《带反向的算子》</b><br/>• 写反向的五种方式<br/>• 为反向保存的张量、重计算对算子的要求"]
        N12["<b>12《融合优化器》</b><br/>• AdamW 的三种实现与框架怎样选<br/>• 优化器状态存在哪、怎样进 checkpoint"]
        N13["<b>13《FP8 训练算子：缩放系数从哪来》</b><br/>• delayed scaling 的跨步状态：存在哪、谁更新、重计算与多卡<br/>• current、按块、MXFP8 三种无状态 recipe，什么时候选哪种"]
        N11 -- "训练里多出的算子" --> N12
        N12 -- "另一类跨步状态" --> N13
    end
    subgraph P7["第七部分：运行、排障与选择"]
        direction TB
        N14["<b>14《算子的运行与排障》</b><br/>• 一次调用的全过程、和编译器与 CUDA Graph 的配合<br/>• 先确认选中了谁，再按症状查"]
        N15["<b>15《多实现的选择与回退》</b><br/>• 各套选择机制按绑什么、什么时候定横向比较<br/>• 评判选择层的四个条件，静默回退还是报错"]
        N14 -- "再横向比较" --> N15
    end
    P1 -- "同样的步骤，多绑一样东西" --> P2
    P2 -- "绑的东西从权重换成跨步的状态" --> P3
    P3 -- "几样东西同时绑" --> P4
    P4 -- "绑的东西到调用时才知道" --> P5
    P5 -- "再多一个反向和训练状态" --> P6
    P6 -- "每类都有多个实现" --> P7
```

**说明**：

- 从[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)起，讲一类算子的每一篇用同一个骨架：这类算子算什么（公式加一个能手算的小例子）→ 自己实现一个最小的（CPU 上能跑）→ 现有几种实现各是怎么做的 → 什么时候选哪种 → 接进引擎要实现哪些接口、怎么被选中 → 测试与验收；
- 第一部分：《算子的实现路线》讲三条实现路线、三种融合办法和取舍，后面各篇讲「几种做法」时都用这些名字；《无状态小算子——RMSNorm、激活与 RoPE》是这个骨架用在最简单的一类算子上，注册成 PyTorch 算子、用 `CustomOp` 接进 vLLM 的完整过程也在这一篇；
- 第二部分是两类线性层：低比特线性层绑权重布局，构造时选 kernel、加载后重排；LoRA 线性层的基座可以是任何一种低比特实现，多出的那一半绑每个请求各自的 adapter；
- 第三部分是两类带跨步状态的序列算子：attention 的 KV cache 随序列增长、每步追加；线性注意力与 SSM 的状态定长、每步原地改写，沿用 attention 后端那套框架，但后端由层的类型直接定；
- 第四部分：MoE 层同时绑专家权重的布局、跨卡通信方式和本步的 token 数，分上下两篇，上篇讲算什么、怎样分段和现有实现，下篇讲两次决定、调参与接入；
- 第五部分：通信和采样计算上毫无关系，放在一起是因为选择方式相同，都要到调用时按输入判断；
- 第六部分：反向、优化器、FP8 的缩放系数，推理侧都没有对应物；优化器和 delayed scaling 是训练里的两类跨步状态；
- 第七部分放在最后：排障的办法对前面每一类都适用；横向比较要等读者把每一类都见过。

## 章节结构与分章导读

### 1. 算子的实现路线

后面每一篇讲「这类算子现有几种实现」时，用的都是这一篇的词汇。它用「加残差、RMSNorm、量化成 FP8」三步做例子，把三条实现路线各走一遍，再讲怎样和前后的算子融合、用几种技术栈各怎么写同一个 RMSNorm、手写的 kernel 怎样让 Python 调到，最后给一张判断图。**同一个算子，有哪几种做出来的办法，各在什么时候合算？**

这一篇会讨论：

- 三条实现路线，说的是 kernel 从哪来：原语组合用后端已有的，直接手写是自己写，调外部库是用别人写好的；三步在 CPU eager 下是 16 次 ATen 调用、每元素读写 87 字节，融成一个 kernel 是 7 字节，拆成两个手写 kernel 是 11 字节（主体张量单次读写模型，不是实测）；
- 怎样和前后的算子融合：把相邻几步合进一个 kernel，中间结果就不用写回显存再读出来。办法有三种：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子。vLLM 把 RMSNorm 这类算子推迟到最后才展开成原语，前两种办法才都能用；
- 调外部库交的三样：一层薄封装、版本钉、能力声明；
- 手写的技术栈：vLLM v0.35.0 在 GPU 上用到 CUDA C++、CUTLASS、CuTe DSL、FlyDSL、Triton、TileLang、Helion 七种，CPU 上是向量类型加 OpenMP；按场景押注、控制数量；
- 手写的 kernel 怎样让 Python 调到：注册成 PyTorch 算子、Triton 这类 Python DSL 直接调、外部库的 Python 包；只有 C++ / CUDA 写的，或者要带着 schema 进编译图的，才需要注册；
- 一段计算走哪条：先问在不在每步都跑的热路径上，再看耗时由搬多少字节决定还是由运算量决定；把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器是整图级的另一类做法，vLLM 不走。

核心问题是：

> **同一份契约有哪几种做法，各在什么时候选？[^q1] 手写的 kernel 有哪几种办法让 Python 调到，什么时候才需要把它注册成 PyTorch 算子？[^q2]**

实践：这一篇没有配套脚本。读 `csrc/torch_bindings.cpp` 里 `rms_norm` 的 schema，再在 `vllm/model_executor/layers/activation.py` 里找一个直接启动 Triton kernel 的 `forward_cuda`，对照两种入口。

文章：[《算子的实现路线》](/operator-implementation-routes.html)

### 2. 无状态小算子——RMSNorm、激活与 RoPE

第一类算子什么都不绑：每个元素只做几次运算，耗时由搬多少字节决定；不绑权重布局，也不绑跨步的状态，所以哪个时间点定实现都行。以 RMSNorm 为主角，用后面各篇共同的骨架走一遍，最后看同一类的激活与 RoPE。**这类算子该用原语还是手写 kernel，开不开编译时答案为什么不同？**

这一篇会讨论：

- 算什么：`[1, 2, 3, 4]` 一行手算；同一个公式的两种舍入顺序得到 1.859375 和 1.8671875，差 bf16 的一格，都对；「算对」定义成与基准的差不超过 atol + rtol × 基准值，bf16 是 atol = 1e-3、rtol = 1.6e-2；
- 最小实现：七行原语写的参考实现，也就是 vLLM 里 `ir.ops.rms_norm` 的那一份；
- 现有实现：`vllm_c` 的 CUDA kernel 一行交给一个线程块；开编译时 Inductor 生成的 kernel；加残差、量化的融合 kernel；Oink、AITER 两个外部库；
- 什么时候选哪种：不开编译时参考实现是 8 个 kernel、每元素 36 字节，手写的 `vllm_c` 是 1 个 kernel、4 字节，所以优先级表默认 `["vllm_c", "native"]`；开编译时参考实现能被 Inductor 融合，默认 `["native"]`、`custom_ops` 默认 `none`；块量化的 FP8 模型在 H100 上是例外；v0.35.0 的 `LlamaMLP.forward` 把一部分融合直接写进模型代码；
- 接进引擎：一个 PyTorch 算子的五个部分（schema、挂在 DispatchKey 上的实现、Fake 实现、测试与 `opcheck`、`.so` 与 wheel）；`CustomOp` 在构造时用 `dispatch_forward` 选一个 `forward_*` 存起来，v0.35.0 的 `vllm/` 下有 46 个这样的类；`forward_native` 里已弃用的 vLLM IR 留下的两条做法；
- 测试：每个实现和参考实现做四项比对，数值比对、对选择的断言、`opcheck` 各挡一种错；
- 同一类的激活与 RoPE：各对应哪个 `CustomOp` 类、有哪些实现，换一个算子要改哪几处；
- 六样东西（契约、实现、选择、与编译器的接口、测试、交付）缺一样时的后果，以及别的算子在这六样上多交什么。

核心问题是：

> **vLLM 的 `RMSNorm` 层在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？[^q3] 同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？[^q4]**

实践：这一篇没有配套目录。照文中贴的代码，在 CPU 上把 `[1, 2, 3, 4]` 按「先舍入再乘」和「连乘完再舍入」两种顺序各算一遍，看第三个元素差的那一格；第五章末尾的脚本在 CPU 上用 Inductor 把同一段「加残差 + RMSNorm + 量化」编译两次，看夹进一个自定义算子后 kernel 的边界落在哪里（需要 PyTorch 2.4 及以上和一个 C++ 编译器）。

文章：[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)

### 3. 低比特线性层

权重以 4 bit 或 8 bit 存放的线性层。kernel 一边读压缩过的权重一边做矩阵乘，而怎样读取决于权重在显存里怎么排，所以这类算子比 RMSNorm 多三样：读懂权重格式、加载后把权重重排成 kernel 要的布局、声明自己能处理哪些格式。**为什么这类算子必须在加载时就定下实现？**

这一篇会讨论：

- 名字怎么读、各算什么：W4A16（4 bit 整数加每组一个 scale，对称量化存成 `uint4b8`，`group_size` 是多少个权重共用一个 scale）和 W8A8（int8 或 FP8，权重和激活各带 scale，算子叫 scaled_mm），以及 MXFP4、NVFP4、MXFP8、MXFP6；各有一个手算例子；
- 最小实现四步：解包、减偏置、乘 scale、矩阵乘；同一份 4 bit 权重沿输入维和沿输出维两种打包，读错布局不报错，只是结果错；
- 自己写一个最小的 Triton kernel：W4A16 的矩阵乘里权重一直是打包的 int32，K 循环里边读边解包、乘本组 scale 再做 `tl.dot`，解出的权重不落回显存（`qkv_proj` 一步搬 13.0 MB，先解包再乘是 113.6 MB）；一个 K 块不能跨组，和 CPU 参考对拍；
- 现有实现各自的布局：Marlin 按 16 × 64 的 tile、按 Tensor Core 里每个线程持有的 8 个元素重排；Machete 按 64 × 128 的块预打包；ExLlama、Triton W4A16、CPU 的两个实现各不相同。Llama 3 8B 的 `qkv_proj` 在这些 kernel 下 `qweight` 都是约 12.6 MB，顺序各不相同；
- Humming：外部包 `humming-kernels`（v0.35.0 的 CUDA 依赖钉了 0.1.20），九张表的 CUDA 列表里各有一个包装类，能跑 int8、FP8 激活的 W4A8，这一点 Marlin 做不到；H100（compute capability 90）上 `prioritize_humming` 把它挪到 Marlin 前；
- 部署者选格式看三件事：一步的 token 数 M（H100 上 `qkv_proj` 在 M 小于 164 时 W4A16 最快，以上 FP8 的 W8A8 最快）；GPU 是哪一代（FP8 的 W8A8 从 Ada 起，FP4 的 W4A4 从 Blackwell 起，更老的卡退回 16 bit 激活）；激活有没有异常值（有时 FP8 比 int8 稳）；
- 九张候选表共 110 个条目，按格式分、按平台列、按性能排；同一个 GPTQ 4 bit checkpoint 的 `qkv_proj` 在 H100 上选到 Machete，A100 和 B200 上选到 Marlin；
- 接口：`is_supported`、`can_implement`、`process_weights_after_loading`、`apply_weights`，各在什么时候被调；树外用 `register_linear_kernel` 追加到表尾；挂了 LoRA 时基座的矩阵乘仍走这里的 kernel，低秩增量由另一组算子单独算出再加上；
- 选不到时：mixed precision、int8、FP8 的表里没有兜底，抛 `ValueError` 并列出每个候选的理由；四种新格式退到模拟实现；
- 测试三类：重排（和 Python 参考逐元素相等）、矩阵乘（和「激活 × 解量化后的权重」比，容忍度较宽）、选择（期望的类名）。

核心问题是：

> **低比特线性层为什么必须在加载模型时就定下用哪个 kernel，运行中不能换？[^q5] 自己写一个低比特线性层 kernel 接进 vLLM v0.35.0，要实现哪几个方法，各在什么时候被调？[^q6]**

实践：`low-bit-linear/` 下的 `w4a16_linear.py` 在 CPU 上把 8 个 4 bit 数打包进一个 int32、解包、乘 scale、做矩阵乘，和未量化的 `F.linear` 比误差，并对比两种打包布局；`scaled_mm.py` 是 int8 与 FP8 的 scaled_mm；`format_roofline.py` 算三种格式在 `qkv_proj` 上的时间下界，只用 Python 标准库；`triton_w4a16.py` 是边读边解包的 Triton kernel，和 `w4a16_linear.py` 对拍。

文章：[《低比特线性层》](/low-bit-linear-layer-operators.html)

### 4. LoRA：按请求挂不同 adapter 的线性层

LoRA 线性层在基座的矩阵乘 $$xW$$ 旁边加一条低秩支路 $$s \cdot (xA)B$$。基座整批共用；A、B、s 每个请求不同，也可以不挂，所以同一批里各行乘的矩阵不同。它比低比特线性层多绑一样东西：每个请求各自的 adapter。**同一批里各行挂不同 adapter 时，adapter 的权重放在哪，每一步怎样让 kernel 找到它？**

这一篇会讨论：

- 算什么：hidden 4、rank 2 的三个请求手算；计算量不到基座的 1%（Llama 3 8B、rank 16 时 0.60%），难处在每行乘的矩阵不同，基座那次矩阵乘帮不上；rank 不同的 adapter 补 0 到最大 rank；
- 四个最小版本：按请求循环、按连续段（SGMV）、按 adapter 分组、每行取自己的（BGMV），矩阵乘次数依次是请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次批量矩阵乘；结果在容忍度内相等，不逐位相等；
- 自己写一个最小的 Triton kernel：shrink、expand 各一次启动算完所有组，难点是每组行数每步都变、grid 却要启动前定下，做法是把排序索引表交给 kernel，grid 按组开满、行数不够的 program 早退，按行号取 `x`、按槽位号读 A、B，都不复制；
- 槽位布局：`lora_a_stacked` 每片 `[max_loras, 1, max_lora_rank, in]`，`lora_b_stacked` 每片 `[max_loras, 1, out, max_lora_rank]`，缩放系数在加载时乘进 B；`qkv_proj` 三片、`gate_up_proj` 两片；
- 现有实现：vLLM 在 CUDA、ROCm 上用两个 Triton kernel，稳定排序得到按槽位排好的行号表，每个线程块按行号从原矩阵取行，`x` 不搬动；shrink 沿 `in` 做 split-K，expand 沿 `out` 分块加回基座输出，两步之间要等 shrink 全部加完，所以分两次启动；CPU 用 PyTorch 原语，XPU 用外部包的 BGMV kernel；MoE 层上的 LoRA 插在专家实现内部；
- 别处的做法：S-LoRA 让 adapter 和 KV cache 共用一个按页分配的池，按真实 rank 占页；SGLang 默认的 `csgmv` 仍是固定槽位，组再切成定长段、按真实 rank 屏蔽补 0 的列；FlashInfer 的 `SegmentGEMMWrapper` 用 grouped GEMM 做按连续段的矩阵乘；训练侧只训一个 adapter，重点换成反向、张量并行下 A、B 怎样摆、融合；
- 怎么选：一张按 adapter 数、rank、混杂程度、prefill 与 decode 排的判断表；v0.35.0 里没有候选表，一个平台一个 `PunicaWrapper`；槽位的显存账，固定槽位还是统一分页；
- 接进 vLLM：基座权重处理完后，`from_layer` 把层换成 23 个 `*WithLoRA` 之一，前向是基座的 `quant_method.apply` 加 `punica_wrapper.add_lora_linear`，基座是哪种低比特实现都可以；槽位由两层 LRU 管理；编号表和槽位预分配、原地写，才能进 CUDA Graph；
- 测试：和逐 adapter 循环的参考比，bf16 层测试的容忍度是 `rtol = 3e-2`、`atol = 2e-2`。

核心问题是：

> **LoRA 线性层绑了什么，哪些在加载时定、哪些每一步才定？[^q7] 自己写一个 LoRA kernel 接进 vLLM v0.35.0，要实现哪些接口，怎样被用上？[^q8]**

实践：`lora/` 下的 `lora_min.py` 把各 adapter 按槽位堆成大张量，四个版本在手算例子和一个 8 请求的批上对数并数矩阵乘次数，最后按 vLLM Triton kernel 的做法建每步的编号表；`triton_lora_shrink_expand.py` 是按组取行的 shrink、expand 两个 Triton kernel，和 `lora_min.py` 的参考对拍。

文章：[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html)

### 5. attention 后端与 KV cache

attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存。显存怎么排、谁来写、每步告诉 kernel 去哪里读，这三件事必须和 kernel 对得上，所以它们和 kernel 一起构成一个后端。**为什么换 attention 实现要整个后端一起换？**

这一篇会讨论：

- 一步 attention 的手算（2 个 head、3 个 token），KV cache 为什么存在、为什么分页；block、`block_table`、`slot_mapping`：slot = 块号 × 块大小 + 块内偏移，补齐的位置写 −1；
- 最小实现：约 100 行 PyTorch，分配、按 `slot_mapping` 写、按 `block_table` 读，prefill、decode、混合 batch 的结果和不分页的实现对照；
- 自己写一个最小的 Triton kernel：decode 时一个 program 负责一个（请求，query head），在 kernel 里查 `block_table`、逐页直接读分页的 K、V，不先拼成连续历史，边读边做 online softmax；GQA 不复制 K、V，最后一页不满的位置靠掩码；
- v0.35.0 的统一约定：整个模型所有层的 KV cache 是一块缓冲区，每层拿到的是它上面的一个四维视图，逻辑形状固定为 `[B, H, N, C]`，物理布局是六种之一，全模型统一；Llama 3 8B 默认配置下一个块在一层里占 256 KiB；
- 现有后端的差别：`FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 把 K、V 拼在最后一维，`CPU_ATTN` 每个 head 里 K、V 各一段，`ROCM_ATTN` 拆成两个平面，MLA 类只存一个潜向量；`FLASHINFER` 把 batch 分成 decode 和 prefill 两段、要提前 `plan`；
- FP8 与 NVFP4 KV cache：按张量的 `k_scale`、`v_scale` 来自 checkpoint，没有就取 1.0；读取时要么读入后乘 scale 反量化，要么把 Q 也量化成 FP8、把 scale 并进分数和输出；NVFP4 KV cache 只有 `FLASHINFER` 支持；
- 怎么选：层构造时平台给优先级表，每个后端的 `validate_configuration` 说行不行，取最靠前的合格者；H100 上默认 `FLASH_ATTN`，B200 上默认 `FLASHINFER`；一个都不合格或指定的不合格都是 `ValueError`，没有兜底；
- 一个后端的三个类：`AttentionBackend`（声明能力、对 KV cache 提要求）、`AttentionMetadataBuilder`（每步一次 `build`）、`AttentionImpl`（每层每步一次 `do_kv_cache_update` 和 `forward`）；
- CUDA Graph 的三条约束（每步变化的张量只能原地改写、补齐的行不能影响结果、看数据才能定的事放进 `build`）和 `_cudagraph_support` 的四个级别，全模型取最低的；
- 滑动窗口与 prefix caching：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`，窗口外的块换成 0 号块；prefix caching 按整块命中，命中的 token 不进本步的 query，块表前几列和别的请求共用；
- 测试：和连续历史上的参考实现比，默认 `atol` = `rtol` = 1e-2。

核心问题是：

> **为什么换 attention 实现要整个后端一起换？[^q9] 一个后端要交出哪几样东西，各在什么时候被调用？[^q10]**

实践：`attention-backend/` 下的 `paged_attention.py` 在 CPU 上实现带分页 KV cache 的 attention，并和不分页的结果对照；`kv_layouts.py` 在两种物理布局下手算同一个格子的位置，并试各后端拆 K、V 的两种 `view`；`fp8_kv_cache.py` 把 K 按 `k_scale` 存成 FP8 再用两种读法读回，比较 scale 取校准值和取 1.0 的误差；`prefix_and_window.py` 对照 prefix caching 命中时的元数据和滑动窗口按窗口读的结果；`triton_paged_decode.py` 是按 `block_table` 逐页读的 decode kernel，两种布局各和 `paged_attention.py` 对拍一次。

文章：[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html)

### 6. 线性注意力与 SSM：带定长递推状态的算子

混合模型里，一部分 attention 层换成了线性注意力或 SSM 层：Qwen3-Next-80B-A3B 有 48 层，每 4 层里只有 1 层是 attention，另外 3 层是 Gated DeltaNet。这类层也绑一份跨步的状态，但它不随序列增长：每个请求在每个 GDN 层只有一个 conv_state 和一个 ssm_state，Qwen3-Next 上合计约 1.05 MiB，每来一个 token 原地改写一次。**状态定长、原地改写，对实现和接入各意味着什么？**

这一篇会讨论：

- 算什么：线性注意力、Gated DeltaNet、Mamba2 都是「带衰减的线性注意力」，每个 head 一个定长状态矩阵，每个 token 先衰减、再写入、再读出；GDN 写入前先减去旧值；递推前还有一个宽度 4 的短卷积，要留最近 3 个输入；
- 同一个式子的三种算法：逐 token 递推、一次性矩阵、按块（块内矩阵乘，块间只串行传一个状态，GDN 块长 64），3 个 token 手算一遍；
- Mamba-1 与 Mamba-2 的分界：Mamba-1 每个通道、每个状态维各有自己的衰减，块内写不成矩阵乘，只能并行前缀扫描；Mamba-2 每个 head 一个标量衰减，块内是两次矩阵乘；
- 最小实现：CPU 上的逐 token 递推和按块实现对上；块内衰减比要先掩码再取指数，否则上溢成 inf、乘掩码变 NaN，末状态对而输出坏；把块起点状态拆出 u、w 后，解方程组的一步所有块并行；decode 一步按槽位读、更新、写回；一个请求的状态占多少字节；
- 自己写一个最小的 Triton kernel：decode 一步，按 `state_indices` 找槽位、补齐行早退，一块状态读进寄存器、更新、原地写回，中间不落显存；
- 现有实现：vLLM v0.35.0 的 GDN kernel 拷自 flash-linear-attention（Triton，分块六步），Mamba2 的改写自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、SYCL、CPU 几套，不依赖 pip 上的 `fla`、`mamba_ssm`；实验性的 ReplaySSM 平时只把每步写进状态的量追加进一个环、用时从检查点重放，环攒满或走到块边界才写回整份状态；
- 怎么选：没有 attention 那样的优先级表，后端由层类型一对一定下（`MambaAttentionBackendEnum`），kernel 在层的构造函数里按平台和 `--gdn-prefill-backend`、`--mamba-backend`、`--mamba-prefill-backend` 选，有 Triton 兜底；
- 接进 vLLM：后端只有声明类和 builder 两个类，计算写在层里；状态从 KV cache 池里分页，混合模型为了让页一样大，把 attention 的 `block_size` 调大（Qwen3-Next 上 576），再把状态页补齐；
- 覆盖式的状态回不去：prefix caching 在块边界存快照，投机解码给每个草稿 token 留一个槽位；CUDA Graph 只在纯 decode 的 batch 上整图重放；
- 测试：单步（输出和状态）、分块（对参考、切段对不切段）、prefill 接 decode、整模型开关 prefix caching 输出一致。

核心问题是：

> **这类层和 attention 后端一样要连「状态布局 + 每步元数据」一起交，它们差在哪里？[^q11] 同一个递推式，为什么 prefill 和 decode 要用两套 kernel？[^q12]**

实践：`linear-attention-ssm/` 下七个脚本：`linear_attn_hand.py`（3 个 token 用三种算法各算一遍）、`gated_delta_rule.py`（GDN 的逐 token 递推、按块、decode 一步，prefill 接 decode 与一口气递推对照，Mamba2 套用同一套按块代码）、`mamba1_scan.py`（Mamba-1 的并行前缀扫描与 Mamba-2 的块内矩阵对照）、`conv_state.py`（短卷积的 prefill 接 decode）、`state_bytes.py`（Qwen3-Next 的状态字节数和混合模型的 attention 块大小）、`mamba_metadata.py`（一个混合 batch 的 Mamba2 元数据）、`triton_gdn_decode.py`（GDN decode 一步的 Triton kernel，和逐 token 递推对拍）。

文章：[《线性注意力与 SSM：带定长递推状态的算子》](/linear-attention-and-ssm-operators.html)

### 7. MoE 层（上）：算什么、怎样分段、现有实现

一个 MoE 层由路由、分发、专家计算、合并四段组成，每段有多种做法。它同时绑三样：专家权重的布局、跨卡通信方式、本步的 token 数。要说清「用哪个实现」怎样决定，先得知道这一层算什么、vLLM 把它拆成了哪几段、每一段有哪些现成的做法。**一个 MoE 层怎样从逐个专家循环变成一次启动做完，拆成几段以后相邻两段靠什么对上？**

这一篇会讨论：

- MoE 层算什么：7 个 token、4 个专家、top-2 的手算例子里算 14 次 FFN，全算是 28 次；逐专家循环为什么慢，fused 指把（token，专家）对按专家排序后让一个 kernel 做完所有专家的矩阵乘；
- 最小实现：朴素版与排序版，排序版多出 `order`、`offsets`、`inv` 三个索引数组，GPU 上每个专家的段还要补齐到块大小的整数倍；再写一个 Triton kernel，一次启动做完所有专家的矩阵乘；
- 专家分在多张卡上时 token 怎样走：每张卡收齐全部 token，或者只把 token 发给需要的卡；
- 分段：路由、prepare、专家计算、finalize，专家段有 Modular 和 Monolithic 两种接口；专家段和 prepare/finalize 之间靠三样东西对上（同为 Modular 或 Monolithic、激活格式、专家类的 `_supports_parallel_config`）；加权求和由谁做，通过 `TopKWeightAndReduce` 对象商定；分段之后 17 个 prepare/finalize 类和 `experts/` 下 44 个文件里的专家类各写各的，组合数从相乘变成相加；
- 现有的专家实现：Triton、DeepGEMM、vLLM 的 CUTLASS、FlashInfer TRT-LLM、Marlin，差在排序结果怎么交、权重要不要换摆法、加权求和由谁做；FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。

核心问题是：

> **一个 MoE 层算什么，怎样从逐个专家循环变成一次 kernel 启动做完所有专家的矩阵乘？[^q13] vLLM 把这一层拆成哪几段，相邻两段靠什么对上，现有的专家实现差在哪里？[^q14]**

实践：`moe-layer/` 下的 `moe_min.py` 是朴素版、排序版和补齐布局，`triton_grouped_gemm.py` 是分组矩阵乘的 Triton kernel，`moe_modular.py` 的第 1、2 段把最小实现拆成 prepare/finalize 和专家两段。

文章：[《MoE 层（上）：算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)

### 8. MoE 层（下）：选择、调参与接入

同一个模型在不同的机器、不同的部署方式下会用到不同的专家实现。MoE 层绑的三样东西里，专家权重的布局和跨卡通信方式构造模型时就定了，本步的 token 数每一步才知道，所以「用哪个实现」不是一次定下的。**一个同时绑了几样东西的算子，决定怎样拆成几次做？**

这一篇会讨论：

- 第一次决定在构造时：对应量化格式的 oracle 排出候选，每个专家类用 `is_supported_config` 的 14 项检查回答能不能做；跨卡通信方式通过激活格式和 `_supports_parallel_config` 筛候选；`--moe-backend` 手动指定；走完候选表没人答应就报错；选中之后才转换权重；
- 常见部署选到谁：FP8 分块在 H100 上只开张量并行时是 `TritonExperts`，开了专家并行是 `FlashInferExperts`，在 B200 上是 TRT-LLM；H100 上的 NVFP4 模型被 Humming 或 Marlin 按 W4A16 跑；AMD 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER；候选顺序的调整分三种：源码注释写了原因的，只写了偏好、没附基准的，只写了偏好但能从相关类的接口推出原因的（TRT-LLM 的 Monolithic 版排在 Modular 版前面）；
- 第二次决定在每步：块大了空位多，块小了权重重复读，合适的大小跟着每个专家分到几行走；`TritonExperts.apply` 按本步 token 数取分块参数，顺序是覆盖值、用户目录、`configs/` 下的 369 个 JSON（取最近的键）、默认配置；同样每步才定的还有要不要排序、DeepGEMM 还是 Triton；开了 CUDA Graph 时只在捕获时执行；
- 共享专家与合并的重叠：DeepEP high-throughput 的合并跑在通信 stream 上，和计算 stream 上的共享专家同时进行；DeepEP low-latency 把合并拆成「发」和「收」两次启动，共享专家排在中间；
- 加一种专家实现：写一个 `FusedMoEExpertsModular` 的子类，九个方法，在对应 oracle 里登记四处；
- 测试：组合测试把 prepare/finalize 类和专家类两两配对，和逐专家循环的参考实现比，bf16、FP8、INT8 的容忍度是 3e-2。

核心问题是：

> **一个 MoE 层同时绑着专家权重的布局、跨卡通信方式和本步的 token 数，「用哪个实现」这个决定是怎样拆成几次做的，各在什么时候做？[^q15] 要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？[^q16]**

实践：`moe-layer/` 下 `moe_select.py` 重演六种部署的逐个询问；`moe_modular.py` 的第 4–6 段按本步 token 数查分块参数、算补齐多少行；`sorted_experts.py` 是一个新专家类的 PyTorch 版和 Triton 版。

文章：[《MoE 层（下）：选择、调参与接入》](/moe-layer-operators-selection-and-integration.html)

### 9. 通信算子——all-reduce 及其与计算的重叠

张量并行下，行并行线性层的输出是部分和，要跨卡相加。all-reduce 的实现要到调用时才能定：最优实现取决于消息有多少字节，而消息大小随这一步送进模型的 token 数变。all-reduce 还可以拆成 reduce-scatter 和 all-gather 两半，两半各自紧挨着一次矩阵乘，可以和矩阵乘分块交错执行。**每次调用才能定的选择写在哪里，通信又怎样藏到计算后面？**

这一篇会讨论：

- all-reduce 算什么：张量并行下行并行线性层的输出是部分和；Llama 3 8B 每步 65 次（每层 `o_proj`、`down_proj` 各一次，加嵌入层一次），消息从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB；
- 自己写一个：两个进程经共享内存互相读数据，读之前、读完之后各等一次；小消息用一阶段，大消息用两阶段；相加的部分写成 Triton kernel；
- 三类数据通路：直接读对方显存、交换机多播、NCCL；`CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底，各自的范围是一张按 compute capability 和卡数查的上限表；
- 两级结构：启动时把这台机器上不可能用的候选排除，每次调用按固定顺序问 `should_*`；判断只读元信息，不读张量里的数；
- 默认部署里选择会提前做（H100、TP = 4、Llama 3 8B）：1–256 个 token 在编译时把 all-reduce 和后面的 RMSNorm 换成一个融合 kernel，257–512 个在录 CUDA Graph 时选定，再多的才每次调用都问；
- 接进 vLLM：树内给 `CudaCommunicator` 加一个候选，树外换掉整个 communicator；
- 代价：每次调用多几次判断、所有候选的缓冲区常驻、同一个请求的结果可能随拼批对象而变（`VLLM_BATCH_INVARIANT` 管住）、测试矩阵变大；all-reduce 在 CUDA Graph 内，判断在捕获每张图时做一次，所以 `should_*` 只能依赖捕获时就确定的东西；
- 拆开：序列并行在行并行层之后做 reduce-scatter、在列并行层之前做 all-gather，中间逐 token 的运算每卡只做 1/n；拆开后每块数据只有一个去向，GEMM 可以按同样的边界分块，算完一块传一块；
- 重叠的三种做法：分解成几次小 GEMM 用两条 stream 交替（PyTorch 对称内存算子、Transformer Engine 的 `pipeline` / `ring_exchange`）；一个 kernel 里 GEMM warp 写 tile、通信 warp 用交换机规约（vLLM 的 `GemmRsAr`）；GEMM kernel 按信号读输入（PyTorch 的 `_async_input_mm`）。vLLM v0.35.0 没有通用的序列并行改写，由模型代码调 `sequence_parallel.py`；门槛都是「token 数够多才融合」。

核心问题是：

> **all-reduce 为什么不能像线性层、attention 那样在启动时就定下实现？[^q17] all-reduce 已经能按消息大小挑最快的实现，为什么还要把它拆成两半？[^q18]**

实践：`per-step-selection/` 下的 `shm_all_reduce.py` 用两个进程加共享内存写 all-reduce，并按消息大小选实现；`triton_all_reduce.py` 把相加写成 Triton kernel；`rs_ag_overlap.py` 核对 reduce-scatter 加 all-gather 等于 all-reduce，再按「分块 GEMM + 逐块发送」的顺序算一遍，确认分块不改变结果。

文章：[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)

### 10. 采样算子——每步按请求选实现

采样的实现要到每步才能定：融合采样能不能用，看这一批请求各自带了什么采样参数，而这一批的组成每步都在变。采样前后还有两件事：采样之前，logits 要先经过结构化输出的 bitmask、logit bias、惩罚、min-p 等一串改写；打开投机解码时，采样换成拒绝采样。**每步才能定的选择写在哪里，投机解码怎样保证输出的分布不变？**

这一篇会讨论：

- 采样算什么：temperature、top-k、top-p、抽样四步和 Gumbel-max，5 个请求、6 个词的词表手算；
- 自己写：排序版的过滤，由（seed，位置，token 编号）算出、不存状态的噪声，最小的 Triton kernel；
- 不排序的过滤：找一个门槛（vLLM 的 Triton 过滤），或者先抽一个再核对（FlashInfer）；
- 两条路：融合采样（FlashInfer 或 XPU 的一个 kernel 做完过滤和抽样）与分步采样（Triton 过滤 + Gumbel kernel）；
- 融合采样的四个排除条件，以及带 seed 的批为什么不走它：Gumbel kernel 的噪声由（seed，位置，token 编号）散列得到，融合 kernel 的随机数不受每请求的 seed 控制；选择是整批的，一个请求不满足，整批走分步；
- 加一种融合采样 kernel：要改的四处，kernel 要保证 −∞ 的 token 一次都抽不到、大量 −∞ 时不出 NaN；
- 采样之前的改写：model runner 里先屏蔽固定 token、应用结构化输出的 bitmask；`Sampler` 里依次是 logit bias、惩罚、屏蔽词、自定义 processor、思考预算、温度、min-p；它们只改 logits 的值，不影响融合采样的选择；
- 投机解码的验证：按 min(1, p/q) 接受草稿，第一个被拒的位置从 (p − q)+ 归一化后重采样，全部接受再抽一个 bonus；词表 6、两个草稿的手算；vLLM 用四个 Triton kernel 实现，一步里只要有草稿 token，整批走 `RejectionSampler`，不用融合采样；
- 代价与 CUDA Graph：每步多几次判断、同一个请求的结果可能随拼批对象而变（带 seed 管住）、测试矩阵变大；采样在图外，每步都判断；和 all-reduce 对照，选择发生的三个时间点。

核心问题是：

> **每步才能定的选择写在哪里，代价是什么？[^q19] 投机解码的验证怎样保证输出的分布和不投机时完全一样？[^q20]**

实践：`per-step-selection/` 下的 `sampling.py` 实现过滤、两种抽法和由（seed，位置，token）算噪声的 Gumbel-max；`logits_pipeline.py` 按 vLLM 的顺序做 bitmask、logit bias、惩罚、温度、min-p 和 top-k / top-p；`spec_decode_rejection.py` 对一个请求逐位置做拒绝采样，用 50 万次试验核对输出分布；`triton_gumbel.py` 是最小的 Triton kernel，没有 GPU 时用解释器跑。

文章：[《采样算子——每步按请求选实现》](/sampling-operators.html)

### 11. 带反向的算子

训练时每个前向都要配一个反向。这一篇把《无状态小算子——RMSNorm、激活与 RoPE》里只有前向的 RMSNorm 改成能训练的算子，沿用同一组数。**把一个推理算子变成训练算子，要多交什么？**

这一篇会讨论：

- 反向的契约：输入是损失对输出的梯度和前向留下的量，输出是损失对每个输入的梯度；对 `x` 的梯度有两份、对 `weight` 的梯度要跨行相加，RMSNorm 四个数手算、有限差分核对；
- autograd 图：节点、边、保存的张量；RMSNorm 的原语写法建六个节点，多存一份和输入一样大、反向公式并不需要的中间结果；
- 写反向的五种方式：什么都不写、`derivatives.yaml`、`torch.autograd.Function`、`custom_op` 的 `register_autograd`、前向反向各一个手写融合 kernel，以及一张按五个问题选的判断图；
- RMSNorm 的原语版、Function 版、custom_op 版在 CPU 上各写一遍并用 `gradcheck` 验证；为了反向，前向会多返回每行的 $$r$$；
- 自己写一个最小的 Triton kernel：前向、反向各一个，一个 program 算一行；反向的难点是 `dw` 要跨行求和，每个 program 先加完固定的一组行，第二步再按列相加，结果逐位可复现；照 custom_op 版接成算子，和 CPU 参考对拍；
- 为反向保存的张量：保存的是前向那块内存的引用加版本号，原地修改会在反向时报错；Llama 3 8B、8192 个 token 时 SwiGLU 一段三种写法每层存 672、448、224 MiB，32 层是 21、14、7 GiB；
- 省法：只存输入、存低精度、卸载到 CPU、整段重计算，各省多少、各多花什么；
- 重计算对算子的三条要求：随机数从可恢复的生成器取、前向没有只该发生一次的副作用、输入不被原地改；前两条违反时程序不报错；
- 验收：`gradcheck`、`opcheck`，随机算子再加「开、关重计算比梯度」。

核心问题是：

> **把一个只有前向的 RMSNorm 变成能训练的算子，要多交哪几样东西？[^q21] 反向有哪几种写法，各在什么时候选？[^q22]**

实践：`backward-operators/` 下七个脚本：`backward_steps.py`（各张图上的数：反向的两部分、7 行求 dw、加法顺序、dropout 重算）、`autograd_graph.py`（节点与保存的张量）、`rmsnorm_backward.py`（原语版与 Function 版、手算核对、`gradcheck`）、`rmsnorm_custom_op.py`（custom_op 版与 `opcheck`，需要 PyTorch 2.4 及以上）、`inplace_after_save.py`（保存之后原地修改）、`recompute_rng.py`（带 dropout 的一段在重计算下恢复与不恢复 RNG 状态）、`triton_rmsnorm_fwd_bwd.py`（前向、反向各一个 Triton kernel 接成 custom_op，与原语版对拍）。

文章：[《带反向的算子》](/operators-with-backward.html)

### 12. 融合优化器

优化器的一步推理侧没有对应物：它不在模型的前向里，每步训练的最后调用一次，把全部参数原地改掉；它的输入除了参数和梯度，还有上一步留下的两份和参数一样大的张量。这两份张量是跨步的状态：这一步算出来的东西，下一步还要用。**同一个 AdamW 公式，几种实现差在哪里，状态存在哪、怎样进 checkpoint？**

这一篇会讨论：

- AdamW 的一步：公式和 4 个参数的两步手算；状态是每个参数张量一份 `exp_avg`、`exp_avg_sq` 和一个 `step`，是参数的两倍，Llama 3 8B 用 float32 时占 64.2 GB；
- 三种实现算同一个公式，差在循环体拆成几遍：for-loop 每个参数张量 9 次运算；foreach 每个（设备，类型）组 9 次算子调用，每个参数仍读写 80 字节；fused 2 次调用，每个参数读写 28 字节；
- `_fused_adamw_` 是张量列表上的原地算子，schema 里 `Tensor(a!)[]` 标出会被写的列表；一次调用按 65536 个元素一块、每次启动最多 320 块（CUDA 13 构建时 2240 块）分批；
- 默认不是 fused：`fused`、`foreach` 都不指定时，参数在 CUDA 上用 foreach，在 CPU 上用 for-loop；
- 框架怎样选：torchtitan 的配置默认 `fused=True`，另有 `moment_dtype="bfloat16"` 把 $$m$$、$$v$$ 存成 bf16；Megatron-LM 按导入是否成功在 Transformer Engine、Apex、PyTorch 之间回退，退到 PyTorch 时走的是 foreach；
- 自己写一个融合优化器交四样：kernel、标好 `!` 的张量列表 schema、把状态放在 `self.state[p]` 里的 `Optimizer` 子类、和单张量循环版逐步比对的测试；
- 约束与验收：优化器状态不受重计算和多卡归约牵扯，跟着参数切分；录进 CUDA Graph 时步数必须在 GPU 上、参数组要设 `capturable`；状态丢了不报错，验收必须有「存、读、再走一步」的对照。

核心问题是：

> **优化器的一步，状态存在哪里，怎样进 checkpoint？[^q23] PyTorch 的 AdamW 有三种实现，它们各把一步变成多少次算子调用、读写多少字节，没有指定时默认用哪种？[^q24]**

实践：`training-only-operators/` 下的 `adamw_steps.py` 是手算与各张图里的数，`triton_adamw.py` 是一个最小的融合 kernel，`adamw_three_ways.py` 是三种写法、自己的 `Optimizer` 子类和优化器 checkpoint 的对照。

文章：[《融合优化器》](/fused-optimizer-operators.html)

### 13. FP8 训练算子：缩放系数从哪来

训练里的线性层用 FP8 做矩阵乘时，要先把输入和权重乘一个缩放系数 scale，让张量里的数落在 FP8 能表示的范围里。推理时权重不变，权重的 scale 在加载时就定了；训练时权重和激活每步都在变，scale 每一步都要重新定。scale 从哪来，决定了这个算子带不带跨步的状态。**FP8 的缩放系数有几种定法，各给算子带来什么约束，什么时候选哪一种？**

这一篇会讨论：

- 为什么要 scale；delayed scaling 用前面若干步见过的 amax 定这一步的 scale，三步的历史定第四步的手算；
- 带 amax 历史的假 FP8 线性层：前向与状态更新，状态存成 buffer 和经 `get_extra_state` 进 `state_dict` 两种存法；
- Transformer Engine 的 delayed scaling：每个 `Linear` 前向 `scale` [3]、`amax_history` [L, 3]，反向 [2]、[L, 2]，经 `get_extra_state` pickle 成 `uint8` 张量进 checkpoint；TE v2.22.0 默认拒绝加载这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`；
- 跨步状态带来的三条约束：重计算时第二遍前向要换回第一遍之前的状态；多卡时默认把 amax 在组内取最大；CUDA Graph 下状态地址不变、更新放在回放之外；推理侧的 scale 加载时定死，三条都不存在；
- 不带跨步状态的三种 recipe：`Float8CurrentScaling` 整个张量一个 FP32 scale；`Float8BlockScaling` 默认激活和梯度 1×128、权重 128×128；`MXFP8BlockScaling` 每 32 个一块，scale 是 E8M0；
- 粒度的作用：E4M3 每个 2 的幂区间只有 8 个值，scale 取 2 的幂时只改指数不改尾数；比最大的一行小 $$10^5$$ 倍的那一行，整个张量一个 scale 时有 44% 的元素被舍成 0，按块时误差不变；一个尖峰大到 40000 时，整个张量一个 scale 会把没有尖峰的行拖进次正规数区，按块时这些行不受影响；行内有一列通道异常值时，块越短被拖累的数越少，这是 MXFP8 把块缩到 32 的理由；反向梯度上 delayed 与 current 默认用 E5M2，误差约是按块与 MXFP8 用的 E4M3 的两倍；1×128、1×32 的块要从高精度输入量化行、列两份；
- 硬件与选择：delayed 与 current 要 SM ≥ 8.9，按块要 SM ≥ 9.0 且 CUDA ≥ 12.9，MXFP8 只在 SM 10.x；不传 recipe 时 TE 在 SM 10.x 上用 MXFP8，SM 12.0 及以上用 current，其余用 delayed；
- 接进训练框架：TE 里换 recipe 就是换传给 `autocast` 的对象；Megatron-LM 用 `--fp8-format` 打开 FP8、`--fp8-recipe` 选 recipe（默认 `delayed`）；
- 带跨步状态的算子的共同点：和优化器状态、推理侧 KV cache 的对照；两类训练状态丢了都不报错，验收必须有「存、读、再走一步」的对照。

核心问题是：

> **delayed scaling 的缩放系数，状态存在哪里，怎样进 checkpoint？[^q25] TE 的另外三种 FP8 recipe（current scaling、按块缩放、MXFP8），scale 各从哪来、粒度多大，换用它们以后哪些约束不再成立，什么时候该选哪一种？[^q26]**

实践：`training-only-operators/` 下的 `fp8_steps.py` 是手算与各张图里的数，`triton_fp8_quant.py` 是三个量化 kernel，`fake_fp8_linear.py` 是带 amax 历史的假 FP8 线性层、状态的两种存法和重计算的对照；`fp8_scaling_recipes.py` 用 `torch.float8_e4m3fn` 做真实的 E4M3 舍入，对四种 recipe 做手算核对，比较带尖峰与宽动态范围两组输入的误差。

文章：[《FP8 训练算子：缩放系数从哪来》](/fp8-training-operators.html)

### 14. 算子的运行与排障

前面各类算子接进去以后：模型里的那一行调用每一步都被执行，它实际落到哪个实现上；编译器和 CUDA Graph 在中间做了什么；结果不对或者变慢时先查哪里。例子是经过的层最多的 RMSNorm。**结果不对或变慢时，先查什么？**

这一篇会讨论：

- 两种运行方式：不开编译时实现在每次调用里选，开编译时在编译时选一次；同一块 H100 上两种方式默认跑的不是同一个 RMSNorm kernel；v0.35.0 里 CUDA 上有 44 个模型架构默认不开编译；
- RMSNorm 一次调用上的四个选择点（`CustomOp` 构造时选方法、批不变开关、IR 优先级表、PyTorch Dispatcher 按设备），以及每个的结果在哪里查；
- 与编译器的接口：编译器既要看得见原语（才能融合），又要一个能整体替换的节点（融合 pass 才能匹配）；Fake 实现；编译缓存键；
- vLLM 自己的融合 pass：`vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，补的是 Inductor 做不到的三类融合（不透明的手写算子、通信、引擎私有状态）；
- 不透明算子的四项代价：融合断开、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物；
- 与 CUDA Graph 的配合：默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切口也是融合的边界；H100 默认 51 个捕获档位，超过 512 个 token 的 batch 不用 CUDA Graph；
- 排障：各类算子怎样确认实际跑的是哪个实现（一张汇总表，训练侧的融合优化器和 FP8 recipe 也在里面），再按四类症状查：进程起不来、选错实现或悄悄回退、数值对不上、变慢。

核心问题是：

> **vLLM v0.35.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？[^q27] 线上的一个算子结果不对或者变慢了，按什么顺序查？[^q28]**

实践：`runtime-and-selection/` 下的 `runtime_steps.py` 照 vLLM 的规则装候选表、看三次调用各选到谁、算缓存目录名和 CUDA Graph 档位。有 GPU 时再带 `VLLM_LOGGING_LEVEL=DEBUG` 启动一次并存下启动日志，按文中的汇总表找出线性层、attention、MoE 各选中了谁；再读一个 `RMSNorm` 实例的 `_forward_method` 和 `ir.ops.rms_norm.get_priority()`。

文章：[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)

### 15. 多实现的选择与回退

把前面各类算子的选择机制放在一起比较，从比较里得出评判一个选择层的条件，再讨论回退该怎么设计、候选算子该拆多细，以及选择没有写进选择层时会写到哪里去。**一个好的选择层要满足哪些条件？**

这一篇会讨论：

- 一次选择里的五个问题：候选在哪登记、谁判断能不能做、几个都能做时取谁、全都不能做怎么办、怎么知道选了谁；以 Llama 3 8B GPTQ 4 bit 的 `qkv_proj` 在 H100 上的一次选择为例；
- 全部选择机制的比较：一张表写清每套绑什么、什么时候选、能不能在运行中换，结果存在哪列在附录；执行方式（CUDA Graph、编译）怎样改写「每步定」；`PluggableLayer` 与按硬件分开的模型目录不选 kernel，单列；
- 评判选择层的四个条件：有序候选（平台给默认、部署者可覆盖）、实现自己声明能力、表尾有一个必定成功的实现、选择结果可解释可观测；v0.35.0 里没有一套机制四条全满足；
- 满足前三条的 vLLM IR 仍被弃用：四个条件评的是选择层做得好不好，不评这里该不该有一层；
- 回退设计：越细、越频繁、越属于正常工况的回退越应该静默并留下计数，越粗、越一次性、越违背部署者意图的越应该报错；W4A16 若加解量化兜底，Llama 3 8B 每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms，约 8.8 倍；
- 自己写一个 40 行的选择层：候选返回「不能做的理由」，走到兜底就告警，部署者点名的做不了就报错，每次调用才选的只计数；
- 算子粒度：原语和复合算子的回退最便宜；整层算子只在结构稳定且收益显著的地方做，代价是接口膨胀（`FusedMoEFactory` 有 56 个参数）；
- 越层写法：选择写进共用的模型代码、C++ 入口或环境变量时各有什么代价。

核心问题是：

> **一个 W4A16、group size 128 的线性层在 H100 上是怎样选到 kernel 的，候选全都不能做时会发生什么？[^q29] 评判一个选择层看哪些条件？vLLM 的各套机制各满足了几条？[^q30]**

实践：`runtime-and-selection/` 下的 `selection_layer.py` 是一个最小的选择层。再拿自己用的一个 checkpoint，把线性层的配置代进 CUDA 候选表里每个类的 `is_supported` 和 `can_implement` 推一遍，再带 `VLLM_LOGGING_LEVEL=DEBUG` 启动，对照日志里选中的 kernel。

文章：[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)

### 16. 系列总结与通关自测

逐篇回顾上面每个核心问题的答案，把「绑什么、什么时候定」、实现路线与融合办法、每类算子多交什么、测试方法、状态这几条线各落成一张表，最后是判断与计算、跨篇综合、面试题和一份动手任务清单。

文章：[《系列总结与通关自测》](/operator-development-series-recap-and-self-test.html)

## 贯穿全系列的实践线

每篇的「自己实现一个最小的」都在 CPU 上用 PyTorch 完成，验证的是**算得对**，不是跑得快。低比特线性层到 FP8 训练算子各篇再用 Triton 写一个只抓这类算子 GPU 难点的最小 kernel，和 CPU 参考对拍。讲具体一类算子的各篇都有配套脚本，放在练习仓库 `ai-learning-labs` 的 `operator-development/` 下；MoE 层的上下两篇共用一个目录，通信与采样共用一个，融合优化器与 FP8 训练算子共用一个，算子的运行与排障和多实现的选择共用一个：

| 篇 | 配套代码 | 动手做什么 | 要看到的东西 |
|---|---|---|---|
| 《算子的实现路线》 | 无 | 读 `rms_norm` 的 schema，找一个直接启动 Triton kernel 的 `forward_cuda` | 手写的 kernel 有几种办法让 Python 调到 |
| 《无状态小算子——RMSNorm、激活与 RoPE》 | 文中贴的代码和脚本 | 同一行 RMSNorm 按两种舍入顺序各算一遍；用 Inductor 把同一段计算编译两次 | 两个都对的实现差 bf16 的一格；夹进一个自定义算子后融合在哪里断开 |
| 《低比特线性层》 | [`operator-development/low-bit-linear/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/low-bit-linear)：`w4a16_linear.py`、`scaled_mm.py`、`format_roofline.py`、`triton_w4a16.py` | W4A16 的打包、解包与前向<br/>int8 与 FP8 的 scaled_mm<br/>三种格式在 `qkv_proj` 上的时间下界<br/>边读边解包的 Triton kernel | 同一份权重换一种打包，读法就要跟着换；decode 和 prefill 各受什么限制<br/>Triton kernel 和 CPU 参考在容忍度内一致 |
| 《LoRA：按请求挂不同 adapter 的线性层》 | [`operator-development/lora/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/lora)：`lora_min.py`、`triton_lora_shrink_expand.py` | 按槽位堆叠 adapter<br/>四个版本对数、数矩阵乘次数<br/>建每步的编号表<br/>按组取行的 shrink、expand Triton kernel | 四个版本结果在容忍度内相等，矩阵乘次数各不相同<br/>不挂的行、不整除块长的组也对得上 |
| 《attention 后端与 KV cache》 | [`operator-development/attention-backend/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/attention-backend)：`paged_attention.py`、`kv_layouts.py`、`fp8_kv_cache.py`、`prefix_and_window.py`、`triton_paged_decode.py` | 带分页 KV cache 的 attention<br/>几种物理布局<br/>FP8 KV cache 的两种读法<br/>prefix caching 与滑动窗口的元数据<br/>逐页读的 decode Triton kernel | 分页与不分页结果一致<br/>布局决定哪些 `view` 合法<br/>`k_scale` 取校准值和取 1.0 的误差差多少 |
| 《线性注意力与 SSM：带定长递推状态的算子》 | [`operator-development/linear-attention-ssm/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/linear-attention-ssm)：`linear_attn_hand.py`、`gated_delta_rule.py`、`mamba1_scan.py`、`conv_state.py`、`state_bytes.py`、`mamba_metadata.py`、`triton_gdn_decode.py` | 三种算法手算<br/>GDN 的递推、按块与 decode 一步<br/>Mamba-1 的扫描与 Mamba-2 的块内矩阵<br/>短卷积<br/>状态字节数<br/>Mamba2 的元数据<br/>GDN decode 一步的 Triton kernel | 按块与逐 token 结果对上<br/>prefill 接 decode 与一口气递推一致<br/>状态不随序列增长 |
| 《MoE 层（上）：算什么、怎样分段、现有实现》 | [`operator-development/moe-layer/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/moe-layer)：`moe_min.py`、`triton_grouped_gemm.py`、`moe_modular.py` 第 1、2 段 | 朴素版、排序版、补齐布局；分组矩阵乘的 Triton kernel；分成两段的版本 | 三个索引数组；两段靠什么对上 |
| 《MoE 层（下）：选择、调参与接入》 | [`operator-development/moe-layer/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/moe-layer)：`moe_select.py`、`moe_modular.py` 第 4–6 段、`sorted_experts.py` | 逐个询问候选；按本步 token 数查分块参数；写一个新专家类 | DeepEP low-latency 时前 10 个候选被拒<br/>300 个 token 取键 256<br/>补位行输出为 0 |
| 《通信算子——all-reduce 及其与计算的重叠》 | [`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection)：`shm_all_reduce.py`、`triton_all_reduce.py`、`rs_ag_overlap.py` | 共享内存版 all-reduce 与按大小选<br/>相加的 Triton kernel<br/>reduce-scatter 加 all-gather<br/>分块 GEMM + 逐块发送 | 少一次等待就会读到下一次的数；分块不改变结果 |
| 《采样算子——每步按请求选实现》 | [`operator-development/per-step-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/per-step-selection)：`sampling.py`、`logits_pipeline.py`、`spec_decode_rejection.py`、`triton_gumbel.py` | 过滤、Gumbel-max、不存状态的噪声<br/>logits 改写的顺序<br/>拒绝采样 | 同一个 seed 可复现；拒绝采样的输出分布等于目标分布 |
| 《带反向的算子》 | [`operator-development/backward-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/backward-operators) | RMSNorm 的三个带反向的版本、autograd 图、原地修改、带 dropout 的重计算<br/>前向、反向各一个 Triton kernel | 各版本保存了什么；重算两遍不一致时不报错<br/>`dw` 两步归约的结果逐位可复现 |
| 《融合优化器》 | [`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)：`adamw_steps.py`、`adamw_three_ways.py`、`triton_adamw.py` | AdamW 两步手算<br/>三种写法、自己的 `Optimizer` 子类与 checkpoint<br/>一个最小的融合 kernel | 三种写法结果一致<br/>只恢复参数时训练结果不同 |
| 《FP8 训练算子：缩放系数从哪来》 | [`operator-development/training-only-operators/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/training-only-operators)：`fp8_steps.py`、`fake_fp8_linear.py`、`fp8_scaling_recipes.py`、`triton_fp8_quant.py` | 带 amax 历史的假 FP8 线性层<br/>四种 recipe 在几组输入上的误差<br/>三个量化 kernel | 重计算要换回旧状态；量级差很多时，按块的误差不变 |
| 《算子的运行与排障》 | [`operator-development/runtime-and-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/runtime-and-selection)：`runtime_steps.py` | 装候选表、三次调用各选到谁、缓存目录名、补齐档位<br/>有 GPU 时带 debug 日志启动一次，读层对象 | 候选表里多写一个 `native`，后面的就全被截掉<br/>每类算子实际选中了谁 |
| 《多实现的选择与回退》 | [`operator-development/runtime-and-selection/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-development/runtime-and-selection)：`selection_layer.py` | 写一个最小的选择层<br/>把一层的配置代进候选表推一遍 | 换一种 GPU 选到另一个；点名的做不了就报错<br/>推出的结果与启动日志一致 |

表：各篇的配套代码与动手内容

**说明**：

- 没有 NVIDIA 显卡也能做完全部练习：脚本只依赖 PyTorch（个别只用 Python 标准库），在笔记本的 CPU 上就能跑；`triton_*.py` 另要 Triton 3.8 及以上，没有显卡时设 `TRITON_INTERPRET=1`，由解释器在 CPU 上逐个 program 执行；
- 性能数字只引用源码注释、上游 PR 和基准里有出处的，或者按硬件峰值推出的下限，文中注明来源；
- 现有的真实实现（Marlin、Machete、FlashAttention、FlashInfer、DeepGEMM、flash-linear-attention、Transformer Engine 等）需要 NVIDIA 或 AMD 显卡，各篇通过读源码讲清做法和数据布局，没有运行；内层循环的写法指向[《GPU Kernel 工程》](/gpu-kernel-engineering.html)的对应篇。

## 前置要求与说明

### 前置要求

- [《PyTorch 深度实践》](/deep-dive-into-pytorch.html)：Tensor、Dispatcher、自定义算子、autograd；
- [《GPU Kernel 工程》](/gpu-kernel-engineering.html)：CUDA 编程模型、GEMM、attention 与量化 kernel；
- [《大模型推理系统揭秘》](/deep-dive-into-vllm.html)：一个请求怎样穿过 vLLM，KV cache 与调度。

### 框架与版本基线

- vLLM：v0.35.0，它依赖 PyTorch 2.14.0、FlashInfer 0.7.6.post1，CUDA 依赖里钉了 Humming 的 `humming-kernels` 0.1.20（[《低比特线性层》](/low-bit-linear-layer-operators.html)用到）；
- vLLM 里拷入或改写的第三方 kernel：GDN 的来自 flash-linear-attention（文件头写明），Mamba2 的改写自 state-spaces/mamba v2.2.4（[《线性注意力与 SSM：带定长递推状态的算子》](/linear-attention-and-ssm-operators.html)用到）；
- PyTorch：v2.14.0（Dispatcher、`derivatives.yaml`、`torch.optim`、`torch.utils.checkpoint`、对称内存上的通信与 GEMM 重叠算子）；
- 训练侧：Megatron-LM core_v0.21.0、Transformer Engine v2.22.0（[《带反向的算子》](/operators-with-backward.html)、[《融合优化器》](/fused-optimizer-operators.html)、[《FP8 训练算子：缩放系数从哪来》](/fp8-training-operators.html)，以及[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)里训练侧的重叠），torchtitan v0.5.0（《带反向的算子》《融合优化器》用到）；
- SGLang、FlashInfer、Megatron-Bridge：只作对照（SGLang v1.0.0、FlashInfer v0.7.6.post1、Megatron-Bridge v0.8.0），版本在该处写明；
- Triton：3.8.0（[《低比特线性层》](/low-bit-linear-layer-operators.html)、[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html)、[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《线性注意力与 SSM：带定长递推状态的算子》](/linear-attention-and-ssm-operators.html)、[《带反向的算子》](/operators-with-backward.html)里自己写的最小 kernel）；
- 练习代码：在 PyTorch 2.2.2（CPU）上写成；用到 `torch.library.custom_op` 的两个脚本需要 PyTorch 2.4 及以上。

### 关于 vLLM IR

vLLM IR 是 vLLM 在模型层和各家 kernel 之间加的一层函数式算子：一个算子有一份用 PyTorch 原语写的参考实现，各家实现登记在它名下，由一张优先级表决定用哪个。v0.35.0 里 `RMSNorm.forward_native` 仍然调用 `ir.ops.rms_norm`，`rms_norm`、`fused_add_rms_norm`、RoPE 等五个算子还经过它，读源码和排障都会碰到，所以[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#4-多一层的写法vllm-ir已弃用)用一节讲它的思想，[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)讲排障时要知道的事实。上游已决定移除这一层，并计划把其中的算子迁回 `CustomOp`，本系列不讲它的注册与校验细节，也不建议往里加新算子。

### 与《算子工程》的分工

本系列讲一个算子怎么实现、怎么接进引擎。几百个算子作为一个整体怎样分层、放在哪个库、怎样保持数值一致和性能不退、怎样构建交付和演进，由《算子工程：从一个 kernel 到算子库生态》讲，它以本系列为前置。本系列的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)只评判现有的各套选择机制；如果重新设计，一个选择层该统一什么、该分开什么，是《算子工程》最后一篇《一个理想的算子选择层——该统一什么、该分开什么》的主题。

## 章节目录

| 篇 | 标题 | 回答的问题 |
|---|---|---|
| 01 | [算子的实现路线](/operator-implementation-routes.html) | 同一份契约有哪几种做法，各在什么时候选 |
| 02 | [无状态小算子——RMSNorm、激活与 RoPE](/stateless-operators-rmsnorm-activation-and-rope.html) | 什么都不绑的小算子怎么实现、怎么接，开不开编译时为什么选得不同 |
| 03 | [低比特线性层](/low-bit-linear-layer-operators.html) | 绑权重布局的算子怎么实现、怎么接，为什么加载时就要定下 kernel，部署时选哪种格式 |
| 04 | [LoRA：按请求挂不同 adapter 的线性层](/lora-operators.html) | 同一批里各行乘不同的 adapter 时，权重怎样放、每步怎样取、一次启动怎样算完 |
| 05 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html) | 绑跨步状态的算子怎么实现、怎么接，为什么要整个后端一起换 |
| 06 | [线性注意力与 SSM：带定长递推状态的算子](/linear-attention-and-ssm-operators.html) | 定长、原地改写的递推状态怎么实现、怎么接，prefill 和 decode 为什么各要一套 kernel |
| 07 | [MoE 层（上）：算什么、怎样分段、现有实现](/moe-layer-operators-computation-and-implementations.html) | 一个 MoE 层怎样一次启动做完所有专家，拆成几段以后靠什么对上 |
| 08 | [MoE 层（下）：选择、调参与接入](/moe-layer-operators-selection-and-integration.html) | 同时绑几样东西的整层算子，「用哪个实现」怎样拆成几次决定，怎样加一种实现 |
| 09 | [通信算子——all-reduce 及其与计算的重叠](/communication-operators-all-reduce-and-overlap.html) | 每次调用才能定的选择写在哪里、代价是什么，通信怎样和 GEMM 重叠 |
| 10 | [采样算子——每步按请求选实现](/sampling-operators.html) | 按这一批请求的参数每步选实现，logits 改写和投机解码各在哪一步 |
| 11 | [带反向的算子](/operators-with-backward.html) | 把一个推理算子变成训练算子要多交什么，反向有哪几种写法 |
| 12 | [融合优化器](/fused-optimizer-operators.html) | AdamW 的几种实现差在哪，优化器状态存在哪里、怎样进 checkpoint |
| 13 | [FP8 训练算子：缩放系数从哪来](/fp8-training-operators.html) | 缩放系数有几种定法，跨步的状态带来哪些约束，什么时候选哪种 recipe |
| 14 | [算子的运行与排障](/operator-runtime-and-troubleshooting.html) | 一次调用实际落到哪个实现，结果不对或变慢时先查什么 |
| 15 | [多实现的选择与回退](/multiple-implementations-selection-and-fallback.html) | 各套选择机制为什么并存，评判一个选择层看哪些条件 |
| 16 | [系列总结与通关自测](/operator-development-series-recap-and-self-test.html) | 各篇连起来能不能答对、能不能动手 |

表：《算子开发》章节目录

## 最终目标

读完这个系列，拿到下面任何一个任务都知道从哪里下手：

- 给 vLLM 加一种新的低比特线性层 kernel；
- 给一块新硬件写一套 LoRA kernel，用它自己的 `PunicaWrapper` 接进 vLLM；
- 给一块新硬件写一个 attention 后端；
- 给混合模型的线性注意力层写 prefill 与 decode 两套 kernel，并让状态的槽位、快照和 attention 共用一个块池；
- 给 MoE 层加一种专家计算的实现；
- 给张量并行加一种 all-reduce，或一个和 GEMM 重叠的 reduce-scatter；
- 把一个推理用的融合算子改成能训练的；
- 在 FP8 训练里按 GPU 和数据的特点选缩放方式，并说清换了以后哪些约束不再需要；
- 在一个算子的几种实现方式之间做选择，并说得出理由。

[^q0]: 差的东西由这个算子绑了什么决定。RMSNorm 什么都不绑，只差契约、注册、形状推导、接进模型层、测试和打包；低比特线性层绑权重的内存布局，所以构造层时就要选定 kernel，加载后按它重排权重；LoRA 线性层在基座之外还绑每个请求各自的 adapter，所以槽位在构造层时分配，每步按这批请求建「行 → 槽位」编号表；attention 绑跨步存在的 KV cache，所以布局、写入、读取和每步的元数据要作为一个后端一起交，KV cache 按后端提的要求分配一次；线性注意力与 SSM 绑一份定长、原地改写的递推状态，状态随 KV cache 分配，prefill 和 decode 各要一套 kernel；MoE 层同时绑专家权重的布局、跨卡通信方式和本步 token 数，所以拆成几段，构造时选专家实现并拼装一次，每步再按 token 数查一次分块参数。
[^q1]: kernel 从哪来有三条路线：原语组合、直接手写、调外部库；怎样和前后的算子融合有三种办法：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子。先用原语写参考实现，它总是要有的；不在每步都跑的热路径上的计算到此为止。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库。归一化、激活、量化这类带宽受限的小算子，开编译时用原语写、交给编译器自动融合，因为融合比单点快重要；编译器生成的不够快，或者不开编译而这一段在热路径上，才手写。手写或库里的 kernel 打断了前后的融合时，再补一个融合 kernel，用融合 pass 按模式换进图，或在模型代码里直接调。详见[《算子的实现路线》](/operator-implementation-routes.html#四一段计算怎么选)。
[^q2]: 三种。C++ / CUDA 写的 kernel 注册成 PyTorch 算子，Python 里按 `torch.ops.<命名空间>.<名字>` 调；Triton 这类 Python DSL 写的 kernel 本身就是 Python 函数，直接启动；外部库的 kernel 由它的 Python 包提供，import 后调。需要注册的情况：kernel 是 C++ / CUDA 写的；或者要让它带着 schema 出现在 `torch.compile` 的图里，编译器要知道它改写了哪个参数、输出什么形状。RMSNorm 的 `torch.ops._C.rms_norm` 由五样组成：schema（`csrc/torch_bindings.cpp`）、`CUDA` 键上的实现（`csrc/layernorm_kernels.cu`）、Fake 实现（它只改写参数、没有返回值，PyTorch 按空操作处理）、测试（`tests/kernels/core/test_layernorm.py`）、交付（`_C_stable_libtorch` 扩展编成 `.so` 打进 wheel）。详见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#二python-怎样调到一个-kernel)和[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子)。
[^q3]: 构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `rms_norm` 时（开编译时的默认），任何平台都是 `forward_native`。启用时（不开编译时的默认）：CUDA 是 `forward_cuda`；ROCm 是 `forward_hip`，基类里它转调 `forward_cuda`；CPU 是 `forward_cpu`，基类里它转调 `forward_native`。`RMSNorm.forward_cuda` 只在批不变模式下调专门的 kernel，其余也转调 `forward_native`，所以三个平台最后都走到 `forward_native` 里的 `ir.ops.rms_norm`。详见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用)。
[^q4]: 因为开编译时有融合可做，不开时没有。不开编译时，参考实现只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素 36 字节），手写的 `vllm_c` 是 1 个 kernel、4 字节，单点快就是全部，所以默认名单是 `["vllm_c", "native"]`。开编译时，参考实现的原语被替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是不透明的外部调用，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。字节数按主体张量单次读写估算。详见[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)。
[^q5]: 因为每个 kernel 要求权重按它自己的方式排在显存里，而重排是不可逆的一次性操作。选中 kernel 之后，`process_weights_after_loading` 把 checkpoint 布局的权重排成这个 kernel 的布局：Marlin 排成 16 × 64 的 tile，Machete 按 64 × 128 的块预打包，Triton W4A16 改成沿输出维打包。之后显存里只有这一种布局，别的 kernel 读不了；想在运行中换，要么重新加载并重排，要么同时存两份（Llama 3 8B 的 4 bit 线性层权重一份约 3.5 GB）。选择只看形状、类型、`group_size` 等配置，不看权重数值，所以在构造层、权重还没读进来时就能做。详见[《低比特线性层》的第四章](/low-bit-linear-layer-operators.html#四现有实现的做法)。
[^q6]: 四个方法，外加登记。`is_supported`（mixed precision 家族里是 `get_min_capability`，由基类拼成 `is_supported`）和 `can_implement(config)` 是类方法，在构造线性层、选择函数遍历候选表时被调，各返回（能不能，不能的理由）；`process_weights_after_loading(layer)` 在权重加载完之后每层调一次，把层上的参数原地换成 kernel 的布局；`apply_weights(layer, x, bias)` 在每次前向被调。然后把类加进 `kernels/linear/__init__.py` 里对应的候选表，树外用 `register_linear_kernel` 追加到表尾。详见[《低比特线性层》的第七章](/low-bit-linear-layer-operators.html#七把自己的-kernel-接进-vllm)。
[^q7]: 绑两样：每个请求各自的 adapter 权重，和这一步每行该用哪个 adapter。前者在启动时按槽位分配：每个带 LoRA 的层构造时分配 `max_loras` 个槽位，每片按 `max_lora_rank` 留宽（`create_lora_weights`），adapter 第一次被用到时 `activate_adapter` 逐层 `set_lora` 拷进空槽位，rank 小的补 0、s 在加载时乘进 B；槽位满了按 LRU 换出。后者每步定：`make_lora_inputs` 把每个请求的 `lora_int_id` 按 token 数展开，`convert_mapping` 翻成槽位号（不挂为 -1），`LoRAKernelMeta.prepare_tensors` 排序、计数得到 kernel 的编号表。选哪种 kernel 只看平台，在构造 LoRA 管理器时定一次。详见[《LoRA：按请求挂不同 adapter 的线性层》的第二章](/lora-operators.html#二lora-线性层算什么)和[第六章](/lora-operators.html#七接进-vllm)。
[^q8]: v0.35.0 没有 LoRA kernel 的候选表和登记函数。新平台要写一个 `PunicaWrapperBase` 的子类，实现 `add_shrink`、`add_expand`、`add_lora_embedding`、`add_lora_linear`、`add_lora_logits`、`apply_lora_full_linear` 六个方法（需要额外元数据时覆盖 `update_metadata`，支持 MoE 时再实现四个 MoE 方法），并在平台类的 `get_punica_wrapper()` 里返回它的全限定名；`get_punica_wrapper` 在构造 LoRA 管理器时按平台导入它，所有 `*WithLoRA` 层前向时调它的 `add_lora_linear`。同一平台上换 kernel 要改 wrapper 本身；MoE 专家实现要混入 `LoRAExpertsMixin`。每步变化的张量要预分配、原地写，判断要放在主机张量上，才能进 CUDA Graph 和编译图。详见[《LoRA：按请求挂不同 adapter 的线性层》的第六章第 6 节](/lora-operators.html#6-加一种-lora-kernel)。
[^q9]: 因为 attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存，它对这块显存有四方面的假设，换 kernel 时这些假设都会变：形状与布局（K、V 拼在一个格子里、每个 head 内各一段、各一个平面，还是只有一个潜向量；块内先排 token 还是先排 head；一块放几个 token）、写入函数（必须按读取 kernel 认的排法写）、每步的元数据（FlashAttention 要调度表，FlashInfer 要压缩行格式的块号表和提前 `plan` 好的 wrapper，FlexAttention 要掩码）、对 CUDA Graph 的支持程度。KV cache 启动时按选中后端的要求分配一次，运行中不能改，所以后端在层构造时选定，整个进程不换。详见[《attention 后端与 KV cache（上）》的第六章](/attention-backends-layout-write-and-read.html#六现有后端各是怎么做的)。
[^q10]: 三个类。`AttentionBackend` 的子类只有类方法：`get_name`、`get_impl_cls`、`get_builder_cls` 必须实现，其余是能力声明和对 KV cache 形状的要求（`customize_spec`、`supported_kv_cache_layouts`），在层构造时的选择和启动时的 KV cache 规划里被调。`AttentionMetadataBuilder` 的子类每组配置相同的层一个实例，启动时构造，每步在模型前向之前被调一次 `build`，把公共元数据加工成本后端的元数据；录 CUDA Graph 时被调 `build_for_cudagraph_capture`。`AttentionImpl` 的子类每层一个实例，每步被调一次 `do_kv_cache_update`（按 `slot_mapping` 把本步的 K、V 原地写进 KV cache）和一次 `forward`（读 KV cache，结果写进预分配的输出）。Llama 3 8B 的一步是 1 次 `build`、32 次写、32 次读。详见[《attention 后端与 KV cache（下）》的第三章](/attention-backends-selection-and-integration.html#三一个后端的三个类)。
[^q11]: 相同的是三样一起交：一种状态布局（从 KV cache 池里分页）、每步由 builder 建的元数据（哪些请求 decode、哪些 prefill、各自的状态槽位）、按这两样读写的 kernel，换实现要一起换。差别有四点：状态定长，不随序列增长，不开 prefix caching 时每个请求只占 1 块；每步原地改写，不是追加；后端只有声明类和 builder，计算写在层里，层类型一对一决定后端，不走优先级表，kernel 在层的构造函数里按平台和开关选，有 Triton 兜底；prefill 和 decode 是两套 kernel。详见[《线性注意力与 SSM：带定长递推状态的算子》的第六章](/linear-attention-and-ssm-operators.html#六什么时候选哪种)和[第八章](/linear-attention-and-ssm-operators.html#八接进-vllm)。
[^q12]: 三种算法（逐 token 递推、一次性矩阵、按块）结果相同，成本不同。prefill 一次几千个 token，逐 token 要串行几千步且用不上矩阵乘单元，所以用按块：块内是矩阵乘，块间只串行传一个状态，GDN 块长 64 时 4096 个 token 串行 64 步。decode 每个请求只有 1 个 token，按块没有意义，单步 kernel 一次做完「读槽位、更新、写回」。两套 kernel 读写同一个槽位，所以能接力。详见[《线性注意力与 SSM：带定长递推状态的算子》的第二章第 5 节](/linear-attention-and-ssm-operators.html#5-同一个结果的三种算法)和[第四章](/linear-attention-and-ssm-operators.html#四vllm-的-gdn-是怎么做的)。
[^q13]: 路由先在所有专家上给 token 打分，选出分数最高的 top_k 个专家和各自的权重；token 只在选中的专家里算 FFN，结果按权重相加。7 个 token、4 个专家、top-2 的例子里算 14 次 FFN，全算是 28 次。照公式逐个专家循环，kernel 启动次数随专家数线性增长，每次矩阵乘的行数还不同。fused 的做法是把 M × top_k 个（token，专家）对按专家稳定排序，让同一个专家的行挨在一起，一个 grouped GEMM kernel 做完所有专家的矩阵乘。排序版比朴素版多三个索引数组：`order`（排序后第 p 行来自哪个展平下标）、`offsets`（每个专家行数的前缀和）、`inv`（`order` 的逆排列）；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k，这是 `moe_align_block_size` 的输出布局。详见[《MoE 层（上）：算什么、怎样分段、现有实现》的第二章](/moe-layer-operators-computation-and-implementations.html#二moe-层算什么)和[第三章](/moe-layer-operators-computation-and-implementations.html#三自己实现一个最小的)。
[^q14]: 四段：路由（Router）、量化与分发（prepare）、重排 + 专家矩阵乘 + 还原（专家计算）、送回与合并（finalize）；prepare 和 finalize 由同一个类实现，因为两头用同一套跨卡通信机制。相邻两段靠三样东西对上：同为 Modular 或同为 Monolithic 接口；激活格式满足 `is_superset`（`Standard`、`BatchedExperts`、`PaddedStandard`）；专家类的 `_supports_parallel_config` 接受这种通信方式。加权求和由谁做，通过专家段交出的 `TopKWeightAndReduce` 对象商定。现有的专家实现差在三处：排序结果是只交索引（Triton、Marlin）还是拷成按专家连续的缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法（DeepGEMM、Marlin、TRT-LLM 要换）；加权求和在专家段做还是交给 finalize（batched 版交给 finalize）。FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。详见[《MoE 层（上）：算什么、怎样分段、现有实现》的第四章](/moe-layer-operators-computation-and-implementations.html#四vllm-把一层分成四段)和[第六章](/moe-layer-operators-computation-and-implementations.html#六现有的专家实现)。
[^q15]: 拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend` 选出一个专家类，用到的是构造时就知道的东西：量化格式、平台和 GPU 型号、并行配置与跨卡通信方式。权重加载之后按选中的后端转换布局，`make_moe_kernel` 把 prepare/finalize 和专家对象拼成 `FusedMoEKernel`，专家实现从此不能再换。第二次在每一步：`TritonExperts.apply` 按本步 token 数调 `try_get_optimal_moe_config` 取分块参数（覆盖值 → 用户目录 → `configs/` 下的调优 JSON 取最近的键 → 默认配置）。每步的决定只能在不改变权重摆法和激活格式的范围内做；开了 CUDA Graph 时它们只在捕获时执行一次。详见[《MoE 层（下）：选择、调参与接入》的第二章](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现)和[第四章](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数)。
[^q16]: 写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`。登记在 `fused_moe/oracle/` 下对应量化格式的文件里：后端枚举、`backend_to_kernel_cls`、候选表的位置、`--moe-backend` 名字的映射。树外插件不改仓库：平台类重写 `get_moe_backends()`（v0.35.0 只有 FP8 的 oracle 会查它），或者用 `CustomOp.register_oot`、`PluggableLayer.register_oot` 换掉更大的一块。详见[《MoE 层（下）：选择、调参与接入》的第五章](/moe-layer-operators-selection-and-integration.html#七接进-vllm加一种专家实现)。
[^q17]: 线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端形状分配的 KV cache），这些东西启动时就有，而且定了之后换不了。all-reduce 绑的是本次输入的属性：最优实现取决于消息字节数，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB，跨四个数量级；小消息要固定开销小的实现，大消息要带宽利用高的实现。消息大小每步都在变，启动时无从得知，所以所有候选在启动时建好、常驻，`CudaCommunicator.all_reduce` 每次调用按固定顺序逐个问 `should_*`，第一个答应的执行。详见[《通信算子——all-reduce 及其与计算的重叠》的第二章](/communication-operators-all-reduce-and-overlap.html#二all-reduce-算什么)和[第五章](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选)。
[^q18]: 挑到最快的实现，通信仍然排在 GEMM 之后、下一次计算之前。拆成 reduce-scatter 和 all-gather（序列并行）有两个好处：一是中间逐 token 的加残差、RMSNorm 每张卡只做 T/n 个 token；二是每块数据只有一个去向，reduce-scatter 的第 d 块只依赖 GEMM 输出里属于 rank d 的那几行，all-gather 之后 GEMM 的第 s 段只依赖第 s 段输入，于是 GEMM 可以按同样的边界分块，算完一块传一块，把通信藏到计算后面。搬的字节数不变：all-reduce 本来就是 reduce-scatter 加 all-gather。做法有三种：分解成几次小 GEMM 用两条 stream 交替，一个 kernel 里按 tile 交错（vLLM 的 `GemmRsAr`），GEMM kernel 按信号读输入；门槛都是 token 数够多才融合。详见[《通信算子——all-reduce 及其与计算的重叠》的第八章](/communication-operators-all-reduce-and-overlap.html#八把-all-reduce-拆成-reduce-scatter-与-all-gather)和[第十章](/communication-operators-all-reduce-and-overlap.html#十现有的三种重叠做法与选择)。
[^q19]: 写在调用路径上：`Sampler.sample` 里的 `fused_sampler_eligible`，四个条件任一成立就不走融合采样（这一批没有任何请求开 top-k 或 top-p、有请求要返回处理后的 logprobs、有贪心请求、有请求显式带了 `seed`）；更外一层，`GPUModelRunner.sample` 看这一批有没有草稿 token，决定交给 `Sampler` 还是 `RejectionSampler`。判断只读 CPU 上的 NumPy 数组。代价是每步多几次 Python 里的判断、同一个请求的结果可能随拼批对象而变（带 seed 可以管住）、测试矩阵变大；采样在 CUDA Graph 之外，每步都真的执行这些判断。详见[《采样算子——每步按请求选实现》的第五章](/sampling-operators.html#五每步怎样选实现)和[第十章](/sampling-operators.html#十每步才选的代价)。
[^q20]: 用拒绝采样：位置 i 的草稿 token x 以概率 min(1, p(x)/q(x)) 接受；第一个被拒的位置从 max(0, p − q) 归一化后的分布重新抽，之后的草稿作废；全部接受再从下一个位置的 p 抽一个 bonus。一个位置输出 x 的概率是 min(p(x), q(x)) 加上「被拒的概率 × 剩余分布在 x 上的值」，两项之和正好是 p(x)。6 个词的例子里位置 1：min(p, q) = [8, 18, 4, 40, 5, 5]%，被拒的 20% 乘剩余分布 [0, 0.5, 0, 0, 0.5, 0] 得 [0, 10, 0, 0, 10, 0]%，相加就是 p₁ = [8, 28, 4, 40, 15, 5]%。草稿差只降低接受率，不影响分布。详见[《采样算子——每步按请求选实现》的第八章](/sampling-operators.html#八投机解码的验证)。
[^q21]: 三样。一是反向：给定损失对输出的梯度，算出对 `weight` 和对 `x` 的梯度，以一条求导规则或一个 `backward` 的形式交出。二是为反向保存的张量：`x`、`weight` 和每行的 $$r$$，为了不在反向重算 $$r$$，前向通常多返回它作为第二个输出；保存的是前向那块内存的引用，要一直占到反向，所以算子不能原地改写被保存的张量。三是可重放：打开重计算时这一段前向会被执行两遍，算子的随机数要从可恢复的生成器取，前向不能有只该发生一次的副作用。验收上再多一个 float64 下的 `gradcheck`。详见[《带反向的算子》的第七章](/operators-with-backward.html#七为反向保存的张量)和[第八章](/operators-with-backward.html#八重计算不存用时再算)。
[^q22]: 五种。前向能用原语拼出来、保存量和 kernel 数都可接受时，什么都不写，反向由每个原语的规则自动得到；算子要进 PyTorch 主仓库时，在 `derivatives.yaml` 里写一条规则；原语版多存了中间结果、或反向 kernel 太多、而编译器又解决不了时，写 `torch.autograd.Function`，自己决定存什么；前向是外部 kernel、并且要让编译器和导出工具把它当成一个有 schema 的算子时，用 `torch.library.custom_op` 加 `register_autograd`，它只接受函数式的算子；反向的几次读写值得合并时，把后两种的 `backward` 换成一个手写的融合 kernel。详见[《带反向的算子》的第六章](/operators-with-backward.html#六现有的几种写法)。
[^q23]: 优化器的状态是每个参数张量一份 `exp_avg`、`exp_avg_sq`（形状、类型、设备都和参数相同）和一个标量 `step`，存在优化器对象的 `self.state[p]` 字典里，第一次 `step()` 时才创建；Llama 3 8B 用 float32 时占 64.2 GB。它经 `optimizer.state_dict()` 进 checkpoint，键是参数的序号，加载时按构造优化器时的参数顺序对回去。丢了不报错：$$m$$、$$v$$ 从 0 重新累积，步数从 1 开始，头一段更新量和不中断的训练不同。详见[《融合优化器》的第二章](/fused-optimizer-operators.html#二adamw-的一步算什么)和[第七章](/fused-optimizer-operators.html#七优化器的状态)。
[^q24]: for-loop 对每个参数张量做 9 次运算，N 个张量 9N 次，每个参数读写 80 字节（float32）；foreach 每个（设备，类型）组 9 次 `torch._foreach_*` 算子调用，读写量不变，另有一份和全部参数一样大的临时张量；fused 每组 2 次调用（`_foreach_add_` 加步数，`_fused_adamw_` 做其余全部），每个参数读写 28 字节，配合 `GradScaler` 时 32 字节。`fused`、`foreach` 都不指定时不会选 fused：参数在 `cuda`、`xpu`、`mtia` 等设备上时用 foreach，否则（包括 CPU）用 for-loop。详见[《融合优化器》的第五章](/fused-optimizer-operators.html#五pytorch-里的三种实现)。
[^q25]: delayed scaling 的状态是每个 TE 模块的 `scale` 和 `amax_history`（`Linear` 前向 [3] 与 [L, 3]，反向 [2] 与 [L, 2]，L 默认 1024），存在模块的 `fp8_meta` 字典里，同时被 `FP8GlobalStateManager` 的全局缓冲引用；第一次在 FP8 上下文里前向时才按配方创建，所以不能登记成 buffer。它经 `get_extra_state()` 连同配方一起 pickle 成一个 `uint8` 张量，以 `<模块路径>._extra_state` 为键进 `state_dict`；TE v2.22.0 加载时默认拒绝这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`。丢了不报错：scale 回到 1，小于约 0.0156 的数会变粗，不到约 0.001 的变成 0，和不中断的训练不同。详见[《FP8 训练算子：缩放系数从哪来》的第三章](/fp8-training-operators.html#三用历史定-scaledelayed-scaling)和[第四章](/fp8-training-operators.html#四有记忆带来的麻烦)。
[^q26]: `Float8CurrentScaling` 用这一步整个张量的 amax，scale = 448 / amax，FP32；`Float8BlockScaling` 用这一步每块的 amax，块是 1×128（默认用于激活和梯度）或 128×128（默认用于权重），FP32 的 scale 默认向下取到 2 的整数次幂；`MXFP8BlockScaling` 每 32 个一块，scale 以 E8M0（1 字节，只存指数）保存。三者的状态类里没有张量，于是重计算不用换回状态，`_extra_state` 是空张量，CUDA Graph 下没有要放在回放之外的更新，`torch.compile` 可以用；current 只在序列并行时对要 all-gather 的张量做一次 all-reduce，按块和 MXFP8 不需要同步 scale。代价是 current 每次量化多读一遍输入，1×128、1×32 的块在训练时要从高精度输入量化行、列两份。选择：SM 10.x 上用 MXFP8，SM 12.0 及以上用 current（两者都是 TE 在这类 GPU 上的默认）；SM 9.0、CUDA ≥ 12.9 且张量里有量级差很多的部分时用按块；激活有尖峰或要 `torch.compile` 时不选 delayed。详见[《FP8 训练算子：缩放系数从哪来》的第五章](/fp8-training-operators.html#五用这一步定-scale)和[第九章](/fp8-training-operators.html#九te-的实现与怎样选)。
[^q27]: 不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`；按优先级表 `["vllm_c", "native"]` 从前往后问，选出 `vllm_c`；`vllm_c` 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher，按 CUDA 键查到注册的函数；最后启动 `csrc/layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，IR 算子被记成图节点，`VllmIRLoweringPass` 查同一张优先级表选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。详见[《算子的运行与排障》的第二章](/operator-runtime-and-troubleshooting.html#二一次调用经过哪几站)。
[^q28]: 起不来先按启动报错的类型定位。在运行的，先确认出问题的算子实际跑的是哪个实现：带 `VLLM_LOGGING_LEVEL=DEBUG` 看各类算子选中了谁的日志，构造时选的读层对象上的属性，每步才选的对照判断条件，最后用 profiler 核对实际启动的 kernel。之后固定输入和优先级，先单关 CUDA Graph，再与 eager 对照，把问题分到捕获回放、编译路径或 kernel 本身。详见[《算子的运行与排障》的第九章](/operator-runtime-and-troubleshooting.html#九按症状查)。
[^q29]: 构造这一层时，量化方法类把它的形状和量化参数装成一份配置（权重类型 `uint4b8`、bf16 激活、group size 128、无 zero point），`choose_mp_linear_kernel` 沿 CUDA 的七个候选依次检查：类名在 `VLLM_DISABLED_KERNELS` 里的跳过；`is_supported` 不过的跳过；再调 `can_implement(config)`，第一个返回真的被选中。在 H100 上，`qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受；权重加载后被重排成 Machete 的布局，之后不能换。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退：这张表里没有参考实现。详见[《多实现的选择与回退》的第二章](/multiple-implementations-selection-and-fallback.html#二一次选择)。
[^q30]: 四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力；表尾有一个必定成功的实现；选择结果可解释、可观测，成功时也能说明为什么没选更靠前的。v0.35.0 里没有一套四条全满足：已弃用的 IR 优先级表满足前三条；低比特线性层和 MoE 的 oracle 有表和能力声明，但部署者只能删候选或指定一个，mixed precision 等几张表没有兜底，成功时丢弃拒绝理由；attention 后端的理由最完整但都在 debug 级，没有兜底；all-reduce 和采样有兜底，每次调用选了谁却没有记录；`CustomOp` 只有平台到方法的固定映射。详见[《多实现的选择与回退》的第四章](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足四条)。
