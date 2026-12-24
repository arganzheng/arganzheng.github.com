---
layout: post
series: operator-engineering
title: "算子工程（06）：算子在库之间的流动"
subtitle: "Operators Flowing Between Libraries: Sinking into Shared Libraries, Taking Them Back, and Reuse Across Engines"
tags: [Operator, Kernel, vLLM, SGLang, FlashInfer, DeepGEMM, PyTorch, Architecture, AI-Infra]
catalog: true
---

> **更新 @2026-12-25**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期），SGLang 是 v1.0.0，FlashInfer 是 0.7.6.post1，各库的提交经过也写到这一天。讲某次提交时引用的是那次提交的代码。

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)回答了「一个算子现在在哪一层」，[《算子的放置判据》](/operator-placement-criteria.html)回答了「它应该在哪一层」。两篇看的都是 vLLM v0.35.0 这一个时间点。这一篇把时间轴拉开：同一个算子，过去在哪个库，后来搬到了哪个库，搬的时候两边各改了什么。

例子贯穿全篇，还是那两块 H100：vLLM v0.35.0 以 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重切到多块卡上。按行切分的线性层算完要做一次 all-reduce，把各卡的部分和加起来。")=2 服务 Llama 3 8B（bf16，默认配置）。每层 o_proj 和 down_proj 之后各有一次 all-reduce，后面紧跟加残差和 [RMSNorm](# "tip: Root Mean Square Layer Normalization，均方根归一化：x / sqrt(mean(x²) + eps) × weight。")。这三步在 v0.35.0 的默认配置下是 FlashInfer 的一个融合 kernel `allreduce_fusion`；可一年多以前，vLLM 跑这三步用的是自己的 custom all-reduce 加自己的 `fused_add_rms_norm` 两个 kernel，而这个融合 kernel 最早写在 NVIDIA 的推理引擎 [TensorRT-LLM](# "tip: NVIDIA 开源的推理引擎（TRT-LLM），自带一整套通信与融合 kernel。") 里。它经过了三个仓库，才变成 vLLM 在 H100 上的默认路径。本文的核心问题是：

> **一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？[^q0] vLLM 对 FlashAttention 一直维护自己的分支，对 DeepGEMM 先钉上游、五个月后也改成了分支，为什么？[^q1]**

> **算子在库之间的位置不是一次定下的。复用面变大、接口稳定下来，它就往下沉；引擎要改它、要按自己的节奏发它，就把它拿回来。每一次搬动都有代价：两份代码、两个版本、跨仓库的调试。**

## 一、总览

本文按**算子流动的方向**来组织。第二章先把贯穿例子的经过按真实提交日期排出来，后面几章都拿它当样本；第三章讲往下沉（引擎 → 领域库），第四章讲往回拿（领域库 → 引擎的分支或补丁），第五章讲同一个库同时被两个引擎依赖时的样子，第六章讲沉到框架里（引擎 → PyTorch）；第七章把前面的案例归成判据和代价。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个融合算子的经过，到下沉、上浮、复用的判据
flowchart TB
    C2["<b>贯穿例子的经过（第二章）</b><br/>• 融合 all-reduce + RMSNorm 经过三个仓库<br/>• 从接入到默认打开用了 215 天"]
    subgraph GD["四个方向（第三到六章）"]
        direction TB
        C3["<b>下沉（第三章）</b><br/>• 下沉分三步：库里有、引擎切过去、引擎删掉自己的<br/>• PagedAttention 走完三步，custom all-reduce 只被复制"]
        C4["<b>上浮（第四章）</b><br/>• 四种程度：钉上游、分支、补丁、移植<br/>• FlashAttention 一直是分支<br/>• DeepGEMM 先钉上游再改分支"]
        C5["<b>跨引擎复用（第五章）</b><br/>• vLLM 与 SGLang 钉不同版本的 FlashInfer<br/>• 同一个 kernel，两份接入代码"]
        C6["<b>下沉到框架（第六章）</b><br/>• torchtitan 删掉自己的 RMSNorm，改用 PyTorch 的<br/>• PyTorch 把 FlashAttention 从复制改成子模块"]
        C3 -- "反方向：引擎为什么拿回来" --> C4
        C4 -- "两个引擎各钉各的" --> C5
        C5 -- "再往下：沉进框架" --> C6
    end
    C7["<b>判据、代价与迁移步骤（第七章）</b><br/>• 复用面、接口稳定度、迭代速度、谁承担回归<br/>• 双份维护、版本错配、跨仓库调试<br/>• 迁移五步与三类坑：适配、对拍、开关、删除"]
    C2 -- "往下走的那一段" --> C3
    C6 -- "四个方向归成判据" --> C7
    classDef ex fill:#fff3e0,stroke:#b45309
    classDef dir fill:#e3f2fd,stroke:#1565c0
    classDef rule fill:#e8f5e9,stroke:#2e7d32
    class C2 ex
    class C3,C4,C5,C6 dir
    class C7 rule
```

**说明**：

- **样本：贯穿例子的经过**：融合 all-reduce + RMSNorm 在三个仓库里的十二个时间点，按真实提交日期排开（[第二章](#二融合-all-reduce--rmsnorm-从引擎走进-flashinfer)）。
- **方向 ① 下沉到领域库**：引擎 → 领域库，分三步：库里有、引擎切过去、引擎删掉自己的（[第三章](#三下沉引擎的算子进入领域库)）。
- **方向 ② 上浮**：领域库 → 引擎的分支或补丁：钉上游、分支、补丁、移植四种程度（[第四章](#四上浮引擎把外部实现拿回来维护)）。
- **方向 ③ 跨引擎复用**：同一个库横向被 vLLM 与 SGLang 依赖，各钉各的版本，各写一份接入代码（[第五章](#五跨引擎复用同一个库两种钉法)）。
- **方向 ④ 下沉到框架**：引擎 → PyTorch：torchtitan 改用 PyTorch 的 RMSNorm，PyTorch 把 FlashAttention 从复制改成子模块（[第六章](#六下沉到框架pytorch-吸收的算子)）。
- **判据、代价与迁移步骤**：什么时候该往哪个方向走，每走一步付出什么；拿融合 all-reduce 走一遍迁移的五步（接口适配、双实现对拍、切换开关、删除旧实现），以及数值不一致、版本错配、静默回退三类坑怎么查（[第七章](#七下沉与上浮的判据和代价)）。

本文说的「下沉」和「上浮」，指的是算子的代码在[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)那四层之间的移动：

| 方向 | 从 | 到 | 本文的例子 |
|---|---|---|---|
| 下沉 | 引擎专属 | 独立领域库 | 融合 all-reduce + RMSNorm 进 FlashInfer<br/>vLLM 删掉 CUDA PagedAttention，改用 FlashAttention 与 FlashInfer |
| 下沉 | 引擎或训练框架 | 框架与编译器 | torchtitan 的 RMSNorm 换成 PyTorch 的 `nn.RMSNorm` |
| 上浮 | 独立领域库 | 引擎组织下的分支、补丁或移植 | vLLM 的 FlashAttention、FlashMLA、DeepGEMM 分支<br/>SGLang 的 DeepGEMM 分支<br/>SGLang 给 FlashInfer 0.6.15 打的补丁 |
| 横向复用 | 一个领域库 | 多个引擎 | FlashInfer 与 DeepGEMM 同时被 vLLM、SGLang 依赖 |

Table: 本文说的几种流动方向

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 贯穿例子的经过 | 起点：两个 kernel 与 65 次多余的显存往返<br/>进入 FlashInfer：工作区<br/>两个引擎接入：迁移前后的调用链<br/>从可选到默认：新旧实现并存的编译区间 |
| 三 | 下沉 | 下沉分三步<br/>PagedAttention 走完了三步<br/>custom all-reduce：复制，再被另一个 kernel 顶替<br/>下沉的条件 |
| 四 | 上浮 | 四种拿回的程度<br/>FlashAttention 分支里多了什么<br/>DeepGEMM：先钉上游，再改成分支<br/>临时拿回：补丁与移植 |
| 五 | 跨引擎复用 | 两个引擎的依赖与钉版本<br/>同一个 kernel，两份接入代码<br/>钉不同版本的后果<br/>按 kernel 分发 |
| 六 | 下沉到框架 | torchtitan 的 RMSNorm<br/>框架吸收算子时契约不变<br/>PyTorch 吸收的其他算子 |
| 七 | 判据和代价 | 下沉的四条判据与两个决策例子<br/>上浮的理由<br/>三种代价<br/>判定流程<br/>一次迁移的完整步骤<br/>迁移中最常见的三类坑 |
| 八 | 本文小结 |  |
| 九 | 自测 | 9 道题 |

Table: 本文的章节安排

## 二、融合 all-reduce + RMSNorm 从引擎走进 FlashInfer

> **融合的 all-reduce + RMSNorm 是怎样从一个引擎的内部 kernel，变成 vLLM 在 H100 上默认走的路径的？[^q2]**

### 1. 起点：两个 kernel

TP=2 时，o_proj 按行切在两张卡上，每张卡算出的只是部分和，要先做一次 **all-reduce**：两张卡的部分和逐元素相加，结果同时留在两张卡上。接着加残差、做 RMSNorm。不融合的话，这是两个 kernel：

1. all-reduce：vLLM 自己的 custom all-reduce（`csrc/custom_all_reduce.cuh`）。它不经过 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的通用集合通信库，all-reduce、all-gather 等都有，按消息大小和拓扑自动选算法。")，而是让每张卡直接读对端显存里的部分和、自己相加，对小消息延迟更低；消息不小于它的上限 8 MiB（`CustomAllreduce` 的 `max_size=8192 * 1024`）时交给别的实现；
2. 加残差 + RMSNorm：vLLM 自己的 `_C.fused_add_rms_norm`，schema 是 `fused_add_rms_norm(Tensor! input, Tensor! residual, ...)`：两个参数都带 `!`，原地改写。kernel 先算 `residual ← input + residual`，再把 `RMSNorm(residual)` 写回 `input`。

用一组能手算的数走一遍（hidden 取 2，与[《推理侧算子》](/inference-side-operators.html)用的是同一组）：GPU 0 的部分和是 [1, 2]，GPU 1 的是 [10, −1]，残差 [1, 1]，RMSNorm 的权重 [1, 1]。

![all-reduce、加残差、RMSNorm 融合前后 GPU 0 上的缓冲区（玩具数值）](/img/in-post/inference-side-operators-ar-fusion.svg)

**说明**：

- all-reduce 得 [11, 1]，加残差得 [12, 2]，均方根 $$\sqrt{(144 + 4) / 2} = 8.602$$，输出 [1.395, 0.233]（PyTorch 2.2.2 CPU，fp32；存成 bf16 是 [1.3984375, 0.232421875]）；
- 拆开时，all-reduce 的结果 [11, 1] 要写回显存，下一个 kernel 再读进来；融合后这个中间张量不存在，两次 kernel 启动也变成一次。

这笔账放回真实形状。消息是 `[T, 4096]` 的 bf16，每个 token 8 KiB。o_proj、down_proj 每层各一次 all-reduce，嵌入层 `VocabParallelEmbedding` 在 TP > 1 时也有一次，一步 1 + 32 × 2 = 65 次，每一次后面都紧跟一个 RMSNorm（嵌入层之后是第 0 层不带残差的那次）：

| 一步 | 一次的消息 | 拆开时多出的写 + 读，65 次合计 | 按 H100 的 3.35 TB/s 折算 | 多出的 kernel 启动 |
|---|---:|---:|---:|---:|
| decode，64 个请求 | 64 × 8 KiB = 512 KiB | 2 × 512 KiB × 65 = 65 MiB | 约 20 µs | 65 |
| prefill，8192 个 token | 8192 × 8 KiB = 64 MiB | 2 × 64 MiB × 65 = 8.1 GiB | 约 2.6 ms | 65 |

Table: 不融合 all-reduce 与 RMSNorm 时每一步多出的显存往返（Llama 3 8B，TP=2，估算）

**说明**：

- decode 一次只有 512 KiB，读写本身很快，省下的主要是 65 次 kernel 启动；prefill 省下的主要是 8.1 GiB 的显存往返。vLLM v0.35.0 的文档 `docs/design/fusions.md` 给这项融合标的收益是 5–20%；
- 表里只算了中间张量的那一次写和读，是纯带宽的估算，不是实测。

这样的融合 kernel，NVIDIA 先在自己的推理引擎 TensorRT-LLM 里写了：`cpp/tensorrt_llm/kernels/communicationKernels/` 下的 all-reduce 融合 kernel，只服务 TensorRT-LLM。**一个算子开始流动，起点常常是某个引擎为自己写的内部实现**：它先证明融合有收益，别人再来搬。

### 2. 进入 FlashInfer

FlashInfer 在 2025-06-18 合入了提交「feat: add trtllm all-reduce fusion (#1131)」，说明只有一句：「Add all reduce fusion kernels from trt-llm.」0.7.6.post1 里还能看到来源：`flashinfer/comm/trtllm_ar.py` 的函数名都带 `trtllm_` 前缀，工作区初始化的注释写着「Reference: trtllm, cpp/tensorrt_llm/kernels/communicationKernels/allReduceWorkspace.cu」。

这一步把 kernel 从「一个引擎的内部实现」变成了「领域库的公开函数」：

- 契约变成了 Python 函数签名：输入、残差、RMSNorm 的权重和 eps、一个预先创建的工作区，加一个 `pattern` 选择融合到哪一步（只做 all-reduce、加残差 + RMSNorm、再加 FP8 / [NVFP4](# "tip: NVIDIA 在 Blackwell 上引入的 4 bit 浮点格式，每 16 个元素共用一个 FP8 的 scale。") 量化等）；
- 交付变成了 FlashInfer 的 wheel 加 JIT 编译：v0.2.7（2025-06-30）是第一个带它的版本；
- 硬件范围由 FlashInfer 自己扩：最初只能在 compute capability 10.0（Blackwell，SM100）上构建，2025-07-14 的提交「Remove sm100+ requirement for trtllm allreduce kernels (#1249)」给 FP4 量化用到的 SM100 专有指令补了软件实现，从此 H100（SM90）也能用。

契约里那个「预先创建的工作区」，是 kernel 离开 TensorRT-LLM 时必须带走的状态。融合 kernel 不经过 NCCL：每张卡把自己的部分和写进一块**所有卡都能直接读写**的显存，再读对端那一份相加。这些缓冲区和同步用的标志位要在第一次调用前分配好，并把各卡的地址互相交换，这就是工作区。在 TensorRT-LLM 里，它由引擎自己的通信层管理；搬进 FlashInfer 之后，变成了一个由 `create_allreduce_fusion_workspace` 创建、调用时作为参数传进去的对象。贯穿例子里（TP=2，vLLM 按 8192 个 token 创建）`trtllm` 后端的工作区长这样：

![FlashInfer trtllm 后端的 all-reduce 融合工作区（TP=2，max_token_num 8192，hidden 4096，bf16）](/img/in-post/operators-flowing-between-libraries-workspace.svg)

**说明**：

- 三组缓冲区的大小按 FlashInfer 0.7.6.post1 `trtllm_create_ipc_workspace_for_all_reduce_fusion` 里的公式算：`buffer_size = tp_size × max_token_num × hidden_dim × 2` = 2 × 8192 × 4096 × 2 = 128 MiB；[lamport](# "tip: Lamport 式同步：接收方把缓冲区预先填成一个不会出现的「空」值，发送方直接写数据，接收方轮询到值不再是空就算收到，省掉单独的标志位握手。名字来自 Leslie Lamport。") 缓冲区每份同样大，共 3 份，384 MiB（kernel 在三份之间轮换，源码注释称为「lamport triple buffer」：`flag_ptr[3]` 存每份的大小 134217728，`flag_ptr[4]` 存这一轮要清回「空」值的大小）；标志位 `tp_size × BarrierFlagCount × 4` = 2 × 256 × 4 = 2 KiB。**每张卡约 512 MiB，大小跟 `max_token_num` 成正比**，这是接入融合 kernel 的显存代价；
- `workspace_tensor` 是传给 kernel 的唯一参数：7 个 int64 地址，下标 1、3、5 指向对端那张卡。kernel 不需要知道进程组，**进程组只在创建工作区、交换地址时用一次**，第三章讲下沉条件时会用到这一点；
- 后端不止 `trtllm` 一个。vLLM v0.35.0 的 `VLLM_FLASHINFER_ALLREDUCE_BACKEND` 默认 `auto`，先试 `mnnvl`（要求 NVLink 多播），单机上建不起来时退回 `trtllm`，日志里会打出「Initialized FlashInfer Allreduce norm fusion workspace with backend=…」。两个后端的工作区布局不同，图里画的是从 TensorRT-LLM 原样移植过来的那一种。

### 3. 两个引擎接入

FlashInfer 发版两天后，SGLang 在 2025-07-02 接入（「[b200] support trt-llm allreduce fuse rms_norm_add kernel (#7621)」），新增 `python/sglang/srt/layers/flashinfer_comm_fusion.py`，在模型层的 RMSNorm 里调用。vLLM 在 2025-07-11 接入（「Integration SM100 FlashInfer fused allreduce RMSNorm (#20691)」），走的是编译 pass：在计算图里匹配「all-reduce 后面紧跟 RMSNorm」，换成一个调用 FlashInfer 的自定义算子。第一版的自定义算子是这样的：

```python title="vllm/compilation/collective_fusion.py：第一版融合算子（vLLM 提交 fc0f41d10a，2025-07-11，节选）"
def call_trtllm_fused_allreduce_norm(allreduce_in, residual, rms_gamma,
                                     rms_eps, world_rank, world_size, ...):
    # !ref limit +4
    use_flashinfer = allreduce_in.shape[0] * allreduce_in.shape[
        1] * allreduce_in.element_size() <= min(
            _FI_MAX_SIZES[world_size],
            max_token_num * allreduce_in.shape[0] * allreduce_in.element_size())
    if use_flashinfer:
        # !ref fi +1
        flashinfer_comm.trtllm_allreduce_fusion(
            allreduce_in=allreduce_in, residual_in=residual,
            rms_gamma=rms_gamma, rms_eps=rms_eps,
            workspace_ptrs=_FI_WORKSPACE_TENSOR, use_oneshot=True, ...)
    else:
        # !ref fallback +3
        allreduce_out = tensor_model_parallel_all_reduce(allreduce_in)
        torch.ops._C.fused_add_rms_norm(allreduce_out, residual,
                                        rms_gamma, rms_eps)
        allreduce_in.copy_(allreduce_out)
```

节选省略了类型注解、`norm_out` 不为空的分支和十几个传给 FlashInfer 的关键字参数，参数列表按排版重新折了行。

**说明**：

- [消息大小](#limit)不超过上限时调 [FlashInfer 的融合 kernel](#fi)。当时的上限 `_FI_MAX_SIZES` 是 TP=2 时 1 MiB，折合 128 个 token（每个 token 的隐藏状态 4096 × 2 字节 = 8 KiB）；
- 超过上限时[退回原来的两个 kernel](#fallback)：vLLM 的 all-reduce 加 `_C.fused_add_rms_norm`。**引擎接入外部实现时，自己的实现没有删，而是留在同一个算子里当回退**；
- 当时 vLLM 的 Dockerfile 从 git 构建 FlashInfer 的 `v0.2.8rc1`，`flashinfer-python` 还不在 vLLM 的默认依赖里，这个 pass 也要用户在配置里手动打开。

「编译 pass」是 vLLM 接入的关键。vLLM 默认用 `torch.compile` 把模型的前向抓成一张 [FX 图](# "tip: torch.fx 的计算图：每个节点是一次算子调用（如 torch.ops.vllm.all_reduce），边是张量的数据依赖。编译器在这张图上做改写，再交给 Inductor 生成代码。")，交给 Inductor 生成代码之前，先跑一串自己写的改写 pass。`AllReduceFusionPass` 用 Inductor 的 [pattern matcher](# "tip: torch._inductor.pattern_matcher：先用一个普通的 Python 函数写出「要找的子图」（pattern），再写一个「换成什么」（replacement），它在 FX 图里找到所有匹配处并替换。")：`pattern` 函数写「all-reduce 后面接 `fused_add_rms_norm`」，`replacement` 函数写「调一次融合算子」，图里每一处匹配都被换掉。模型代码一行不改，换不换只在编译时决定。迁移前后，o_proj 之后这一步的调用链：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：o_proj 之后那一步的调用链：接入 FlashInfer 之前与 vLLM v0.35.0 的默认配置（H100，TP=2）
flowchart LR
    subgraph BF["接入之前：vLLM 自己的两个 kernel"]
        direction TB
        B1["<b>RowParallelLinear.forward</b><br/>• o_proj 在本卡算出部分和"]
        B2["<b>tensor_model_parallel_all_reduce</b><br/>• CudaCommunicator.all_reduce 按大小选实现<br/>• 512 KiB 走 torch.ops._C_custom_ar.all_reduce"]
        B3["<b>RMSNorm.forward</b><br/>• torch.ops._C.fused_add_rms_norm<br/>• 原地改写 input 与 residual"]
        B1 --> B2
        B2 -- "结果写回显存" --> B3
    end
    subgraph AF["v0.35.0，-O2：FlashInfer 的一个 kernel"]
        direction TB
        A1["<b>编译好的图</b><br/>• 两个节点已被 AllReduceFusionPass 换成一个"]
        A2["<b>vllm.flashinfer_trtllm_fused_allreduce_norm</b><br/>• vLLM 注册的自定义算子（torch.ops 命名空间 vllm）<br/>• 取工作区，选 one-shot 或 two-shot"]
        A3["<b>flashinfer.comm.allreduce_fusion</b><br/>• 来自 flashinfer-python==0.7.6.post1<br/>• pattern = kARResidualRMSNorm"]
        A1 --> A2
        A2 --> A3
    end
    BF -- "编译时替换" --> AF
```

**说明**：

- 左边两个 kernel 都在 vLLM 自己的 `.so` 里（`_C_custom_ar`、`_C`）；右边真正干活的 kernel 在 FlashInfer 的包里，vLLM 只剩一层薄的接入代码（第五章第 2 节逐项对照）；
- 左边的调用链没有消失：不开编译、TP=1、超过上限的那段 batch，仍是分开的两步。只是 v0.29.0 起，两步里的 all-reduce 对不超过 2 MiB 的消息也先用 FlashInfer（第三章第 3 节）。**迁移之后有一段时间，同一个计算在一个进程里有两条路径**，本章第 4 节画出它们并存时的样子；
- SGLang 的接入点不同：它在 RMSNorm 的 `forward` 里直接调 `flashinfer_allreduce_residual_rmsnorm`，这个函数每次都检查 FlashInfer 是否可用、卡数、工作区是否建好，任何一条不满足就返回 `(None, None)`，调用方再走不融合的路。**vLLM 在编译时按 token 数区间决定换不换，SGLang 在每次调用时决定**。

### 4. 从可选到默认

接入之后，这个算子在 FlashInfer 和 vLLM 两边各自演进：

| 编号 | 日期 | 仓库 | 提交 | 变化 |
|---:|---|---|---|---|
| 1 | 2025-06-18 | FlashInfer | #1131 | 从 TensorRT-LLM 移植融合 kernel；06-30 随 v0.2.7 发布 |
| 2 | 2025-07-02 | SGLang | #7621 | 在 B200 上接入 |
| 3 | 2025-07-11 | vLLM | #20691 | 在 SM100 上以编译 pass 接入，超过 1 MiB 退回自己的两个 kernel |
| 4 | 2025-07-14 | FlashInfer | #1249 | 去掉只能在 SM100 上构建的限制 |
| 5 | 2025-11-10 | vLLM | #24248 | 上限按 compute capability 分表，H100（90）一栏 TP=2 为 64 MiB；同时新增 `benchmark_fused_collective.py` |
| 6 | 2025-12-17 | FlashInfer | #2130 | 新的统一接口 `allreduce_fusion` 与 `create_allreduce_fusion_workspace`；2026-01-07 随 v0.6.0 发布 |
| 7 | 2026-02-09 ～ 02-20 | vLLM | #33985、#34299、#34392、#34899 | 改用统一接口；`-O2` 下默认打开；对 DeepSeek V3 的 NVFP4 关掉；升 FlashInfer 0.6.4 后重新打开 |
| 8 | 2026-05-01 | vLLM | #37646 | ROCm 上加入 AITER 的融合 all-reduce + RMSNorm |
| 9 | 2026-08-20 | vLLM | #52998 | 单独的 all-reduce 也默认先用 FlashInfer，随 v0.29.0 发布 |
| 10 | 2026-11-11 | FlashInfer | — | 发布 0.7.4 |
| 11 | 2026-11-30 | SGLang | v1.0.0 | 钉 FlashInfer 0.7.4 |
| 12 | 2026-12-03 ～ 12-07 | FlashInfer、vLLM | v0.35.0 | 发布 0.7.6.post1，四天后 vLLM v0.35.0 钉上它 |

Table: 融合 all-reduce + RMSNorm 在三个仓库里的十二个时间点（提交日期）

![融合 all-reduce + RMSNorm 在 FlashInfer、SGLang、vLLM 之间的时间线](/img/in-post/operators-flowing-between-libraries-ar-norm-timeline.svg)

**说明**：

- 圆圈里的编号对应上表；vLLM 一行的底色是那段时间里默认配置走的实现：2026-02-11 之前是 vLLM 自己的两个 kernel，之后在 `-O2`、TP > 1、H100 上是 FlashInfer；
- **从 vLLM 接入到默认打开用了 215 天**（2025-07-11 到 2026-02-11），从 FlashInfer 移植算起是 238 天。这段时间里上限从 1 MiB 调到 64 MiB，接口换过一次，还新增了专门的基准脚本：默认打开，要等性能和正确性都在 vLLM 自己的基准上站住；
- 两个引擎各自接入、各自调上限、各自换接口：SGLang 在模型层调用，vLLM 在编译 pass 里替换。kernel 是同一个，接入代码是两份（第五章）。

现在的 vLLM 里，第一版那个「超过上限就在算子内部退回」的分支已经没有了。回退换了位置：vLLM 按 token 数把编译切成几个**区间**（`Range`），每个区间各编一份图；`AllReduceFusionPass.is_applicable_for_range` 只在区间上界不超过 `max_token_num` 时返回真，只有这些区间的图被替换。切点由 `VllmConfig._set_compile_ranges` 算：上限折成 token 数，小于 `max_num_batched_tokens` 才加一个切点。同一份代码，卡数不同，并存的样子就不同：

![vLLM v0.35.0 里新旧两份实现并存的数据结构：编译区间与每个区间的图（H100，Llama 3 8B）](/img/in-post/operators-flowing-between-libraries-ranges.svg)

**说明**：

- **两卡时其实没有切点**：上限 64 MiB ÷ 8 KiB = 8192 个 token，正好等于 H100 上 `vllm serve` 默认的 `max_num_batched_tokens`（8192），`_set_compile_ranges` 只在「小于」时加切点，于是只有 `Range(1, 8192)` 一个区间，decode 和 8K prefill 都走融合 kernel，日志里是一行 debug 信息「allreduce-rms fusion will be enabled for all num_tokens」；
- 四卡时上限只有 2 MiB，折合 256 个 token，切成 `Range(1, 256)` 和 `Range(257, 8192)` 两段：decode 融合，8K prefill 落在第二段，图里保留 `vllm.all_reduce` 加 RMSNorm 两步，all-reduce 由通信层按大小选实现；
- 所以「vLLM 自己的两个 kernel 还在用吗」要看配置：贯穿例子（两卡、默认参数）里，开编译后它们一次都不会被调用；换成四卡，或者用 `LLM` 类离线跑（H100 上 `max_num_batched_tokens` 默认 16384，两卡也会切出 `Range(8193, 16384)`），它们就是一半 batch 的实现。

### 5. 小结

- 融合 all-reduce + RMSNorm 的源头是 TensorRT-LLM 的引擎内 kernel，2025-06-18 移植进 FlashInfer，之后被 SGLang（07-02）和 vLLM（07-11）接入；
- vLLM 接入时把自己的两个 kernel 留作回退，215 天后才在 `-O2` 下默认打开；
- FlashInfer 接过来的不只是 kernel，还有它要的状态：每张卡约 512 MiB 的工作区，进程组只在创建它时用一次；
- 回退从「算子内部按大小分支」变成了「按编译区间决定换不换」，vLLM 自己的 kernel 一直没有删；两卡默认配置下只有一个区间，全部走融合 kernel，四卡时 256 个 token 以上回到分开的两步。

## 三、下沉：引擎的算子进入领域库

> **一个引擎写的算子，什么时候才算真的下沉了？[^q3]**

### 1. 下沉分三步

第二章的例子已经显出下沉的步骤。把它和另外两个算子放在一起看：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：一个算子从引擎下沉到领域库的三步
flowchart LR
    S1["<b>第一步：库里有了</b><br/>• 领域库实现同一个契约，对外发布<br/>• 来源可以是这个引擎，也可以是别的引擎"]
    S2["<b>第二步：引擎切过去</b><br/>• 引擎接入库的实现，自己的留作回退<br/>• 先可选，基准站住后再默认打开"]
    S3["<b>第三步：引擎删掉自己的</b><br/>• 回退改由另一个外部实现或原语组合承担<br/>• 构建、测试、基准一起删"]
    S1 -- "引擎写接入代码" --> S2
    S2 -- "回退路径长期没人走" --> S3
```

| 算子 | 第一步：库里有 | 第二步：引擎切过去 | 第三步：引擎删掉自己的 |
|---|---|---|---|
| 融合 all-reduce + RMSNorm | 2025-06-18 进 FlashInfer | 2026-02-11 vLLM `-O2` 默认打开 | 没有：分开的两步仍是不开编译、TP=1、超过上限时的实现 |
| CUDA PagedAttention | FlashAttention 支持块表读分页 KV | 2024-05-08 vLLM 改用自己的 FlashAttention 分支 | 2026-07-02 删除，随 v0.25.0 发布 |
| vLLM 的 custom all-reduce | 2025-04-17 被改编进 FlashInfer，但两个引擎都不调用这一份；能顶替它的是工作区式的 `allreduce_fusion` | 一半：2026-08-20 起 vLLM 对不超过 2 MiB 的消息默认先用 `allreduce_fusion` | 没有：更大的消息仍走它 |

Table: 三个算子在下沉三步上走到了哪里（vLLM v0.35.0）

**一个算子到第三步才算真的下沉了**：库里有了只说明多了一份实现；引擎切过去才开始受益；引擎删掉自己的那一份，维护负担才真的转移出去。

### 2. PagedAttention 走完了三步

vLLM 这个项目最早就是因 PagedAttention 出名的。它的第一个分页 attention kernel 是 2023-03-01 的提交「Implement `single_query_cached_kv_attention` kernel (#3)」，后来演变成 `paged_attention_v1` / `v2`，放在 `csrc/attention/` 下。

**1、库里有了。** FlashAttention 加入了 `block_table` 参数，可以按块表读分页的 K、V；FlashInfer 用 CSR 三数组描述分页（[《算子的放置判据》](/operator-placement-criteria.html)讲过这两种接口）。读分页 KV 的契约从「vLLM 私有的布局」变成了「布局由块表这个显式参数描述」，库可以实现它而不知道 vLLM 的调度器。

**2、引擎切过去。** 2024-05-08 的提交「Use vllm-flash-attn instead of flash-attn (#4686)」让 vLLM 改用自己组织下的 FlashAttention 分支；到 v0.35.0，Hopper 上的默认 attention 后端是 `FLASH_ATTN`，Blackwell 上是 `FLASHINFER`。自己的 PagedAttention kernel 在这两年里一直留在仓库里，有对应的测试和 `benchmark_paged_attention.py`。

**3、引擎删掉自己的。** 2026-07-02 的提交「Delete PagedAttention (#47361)」删掉了 CUDA 构建里的这组 kernel：

| 文件 | 改动 |
|---|---|
| `csrc/libtorch_stable/attention/attention_kernels.cuh` | 删除 667 行 |
| `csrc/libtorch_stable/attention/paged_attention_v1.cu`、`paged_attention_v2.cu` | 删除 190 行、202 行 |
| `csrc/libtorch_stable/torch_bindings.cpp`、`ops.h` | 去掉两个算子的注册与声明 |
| `vllm/_custom_ops.py` | 删除 94 行 Python 封装 |
| `tests/kernels/attention/test_attention.py`、`benchmarks/kernels/benchmark_paged_attention.py` | 测试与基准改写 |
| `CMakeLists.txt` | 从源文件列表里去掉两个 `.cu` |

Table: Delete PagedAttention（#47361）的改动：9 个文件，删除 1472 行、新增 90 行

三步放在一条时间轴上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM 的 CUDA PagedAttention kernel 从进入到删除的时间线（提交日期）
flowchart TB
    T0["<b>2023-03-01 进入</b><br/>• #3 single_query_cached_kv_attention<br/>• 后来演变成 paged_attention_v1 / v2"]
    T1["<b>2024-05-08 切过去</b><br/>• #4686 改用 vllm-flash-attn<br/>• 默认后端不再调它"]
    T2["<b>2025-11-28 最后一个包内调用者消失</b><br/>• #28043 删掉 V0 遗留的 paged_attn.py<br/>• 只剩测试和基准在调"]
    T3["<b>2026-07-02 删除</b><br/>• #47361，9 个文件<br/>• 随 v0.25.0 发布"]
    T0 -- "434 天" --> T1
    T1 -- "569 天" --> T2
    T2 -- "216 天" --> T3
```

**说明**：

- 从切过去到删除用了 785 天。前 569 天里，包内还有调用者（V0 遗留的 `paged_attn.py`）；之后 216 天，它只被测试和基准调用，却仍在 `CMakeLists.txt` 的源文件列表里，每次构建都编一遍；
- 删除前 ROCm 仍在用这组 kernel 的另一份，所以 `csrc/rocm/attention.cu` 里的 `paged_attention` 留了下来。**第三步要等每一个平台都有了替代**，最慢的那个平台决定什么时候能删；
- 删除沿着引用链倒着拆：Python 封装、注册与声明、kernel 源文件、构建列表，测试和基准改写。拆法的细节在[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)。

### 3. custom all-reduce：被复制，后来被另一个 kernel 顶替

vLLM 的 custom all-reduce 走的是另一条路。它的 kernel 先被别人复制了两次：

- SGLang 的 `custom_all_reduce.cuh` 写着「Adapted from vllm v0.8.2」（[《算子的放置判据》](/operator-placement-criteria.html)第六章）；
- FlashInfer 在 2025-04-17 的提交「SM-constraint Communication Kernels (#994)」里加入一份，现在的文件是 `include/flashinfer/comm/vllm_custom_all_reduce.cuh`，开头两行：

```cpp title="include/flashinfer/comm/vllm_custom_all_reduce.cuh：开头的来源说明（FlashInfer 0.7.6.post1）"
// flashinfer: adapted from sglang + vllm code
// refer to: https://github.com/vllm-project/vllm/blob/v0.8.2/csrc/custom_all_reduce.cuh
```

FlashInfer 这一份是为了支持 Nanoflow 的「限定 SM 数的通信 kernel」加的，FlashInfer 自己的 `ulysses.py` 用它。vLLM 和 SGLang 都不调用它。三份代码的来源和使用方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM custom all-reduce 的三份副本：从哪里复制、谁在调用（vLLM v0.35.0、SGLang v1.0.0、FlashInfer 0.7.6.post1）
flowchart TB
    SRC["<b>vLLM v0.8.2 的 csrc/custom_all_reduce.cuh</b><br/>• 复制的源头"]
    V["<b>vLLM v0.35.0：csrc/custom_all_reduce.cuh</b><br/>• 364 行，继续在 vLLM 里演进<br/>• 调用方：CudaCommunicator.all_reduce"]
    S["<b>SGLang v1.0.0：custom_all_reduce.cuh</b><br/>• 在 python/sglang/kernels/aot/csrc/allreduce/ 下<br/>• 799 行，开头写着 Adapted from … v0.8.2<br/>• 已退为回退，默认是自己重写的 CustomAllReduceV2"]
    F["<b>FlashInfer 0.7.6.post1：vllm_custom_all_reduce.cuh</b><br/>• 在 include/flashinfer/comm/ 下<br/>• adapted from sglang + vllm code<br/>• 调用方：FlashInfer 自己的 ulysses.py"]
    SRC -- "原地演进" --> V
    SRC -- "复制后各自改" --> S
    SRC -- "复制后各自改" --> F
```

**复制不是下沉**：代码到了领域库，但原来的引擎没有切过去，维护负担没有减少，反而多出两份要各自修 bug 的副本。

真正开始顶替它的，是另一个 kernel。融合用的 `allreduce_fusion` 有一个只做 all-reduce、不加残差也不归一化的模式，不需要登记输入地址。vLLM 用它接管单独的 all-reduce，分了两步：

| 日期 | 版本 | `VLLM_ALLREDUCE_USE_FLASHINFER` | 512 KiB 的消息（两卡、不开编译，decode 64 个 token）走谁 |
|---|---|---|---|
| 2026-02-26 起 | v0.28.0 及以前 | 默认 0 | vLLM 的 custom all-reduce |
| 2026-08-20 起（#52998） | v0.29.0 及以后 | 默认 1 | FlashInfer 的 `allreduce_fusion`，只做 all-reduce |

Table: vLLM 单独的 all-reduce 改用 FlashInfer 的两步（H100）

**说明**：

- 这又是「先可选、再默认」，间隔 175 天，和融合 kernel 的 215 天是同一套做法；
- 顶替只到一半：H100 上 FlashInfer 接不超过 2 MiB 的消息，再往上到 8 MiB 仍是 custom all-reduce，更大的交给 PyTorch 对称内存或 NCCL（[《推理侧算子》](/inference-side-operators.html)列了整条顺序）。所以 vLLM 自己的 kernel 还不能删；
- 沉下去的不是 vLLM 的那份代码，而是「两张卡把一个张量加起来」这件事。**契约相同，换一个更适合放在库里的实现，也是下沉**。

### 4. 下沉的条件

三个例子里，走得最远的是 PagedAttention，走得最近的是 custom all-reduce。差别落在四件事上：

| 条件 | 融合 all-reduce + RMSNorm | PagedAttention | custom all-reduce |
|---|---|---|---|
| 复用面：有几个使用方 | 高：TensorRT-LLM、SGLang、vLLM | 高：每个推理引擎都要读分页 KV | 每个引擎都要 all-reduce，但各写各的 |
| 接口稳定度：契约能不能不带引擎私有状态 | 能：工作区创建时传一次进程组，之后只传张量 | 能：块表作为显式参数 | 难：CUDA Graph 捕获时要登记缓冲区地址，回调进引擎的进程组 |
| 迭代速度：引擎还要不要频繁改它 | 引擎侧在改上限与匹配模式，kernel 在库里改 | kernel 在库里迭代（FA3、FA4） | 引擎还在调整调用时机与上限 |
| 谁承担回归 | FlashInfer 修 kernel，vLLM 管开关（第七章） | FlashAttention 分支由 vLLM 组织维护 | 各自承担 |

Table: 三个算子下沉程度不同的原因

接口能不能不带引擎私有状态，是这四件事里的前提：[《算子的放置判据》](/operator-placement-criteria.html)讲过，状态耦合高的算子放下去，代价最高。两个 all-reduce 的差别具体在这里：

- **custom all-reduce 和引擎的 CUDA Graph 生命周期绑在一起**。录图时，kernel 读写的是录图那一刻的输入张量地址，对端卡要能直接读这些地址，就得事先拿到它们的 IPC 句柄。vLLM 的做法是 `CustomAllreduce.capture()` 这个上下文：引擎录完所有图、退出上下文时调 `register_graph_buffers`，把本卡图里用到的所有缓冲区地址用 `broadcast_object_list` 在 TP 进程组里交换一遍，再登记进 kernel 的状态。这一步的时机由引擎的录图流程决定，库无法替引擎做；
- **融合 all-reduce 不碰输入张量的地址**。第二章那张工作区图里，跨卡读写的只有工作区自己的缓冲区，地址在创建时交换一次（进程组只用这一次），之后每次调用只传张量和 `workspace_tensor`。录图、重放都不需要再登记什么。

**所以融合 all-reduce 能沉进 FlashInfer，custom all-reduce 的副本却留在各自的引擎里**：前者的契约里没有引擎的录图流程，后者有。2026-08-20 之后 vLLM 用来顶替它的，也正是前一种。

### 5. 小结

- 下沉分三步：库里有了、引擎切过去、引擎删掉自己的；到第三步维护负担才真正转移；
- PagedAttention 走完了三步，从切过去到删除 785 天，最后 216 天只剩测试和基准在调；ROCm 的一份因为没有替代还留着；
- custom all-reduce 被复制进 SGLang 和 FlashInfer，但没有一个引擎切到库的那一份，这是复制，不是下沉；后来顶替它一半工作的是工作区式的 `allreduce_fusion`。custom all-reduce 的契约里带着引擎录 CUDA Graph 后登记缓冲区地址这一步，融合 all-reduce 的契约里没有。

## 四、上浮：引擎把外部实现拿回来维护

### 1. 四种拿回的程度

引擎用一个外部实现，拿到自己手里的程度有四种。从轻到重：

| 程度 | 做法 | 引擎能改什么 | 例子（vLLM v0.35.0 / SGLang v1.0.0） |
|---|---|---|---|
| 钉上游 | 按上游的提交或版本号构建 / 安装，不改代码 | 只能选版本 | vLLM 的 `triton_kernels`（Triton v3.5.1）；2026-09-15 以前的 DeepGEMM |
| 维护分支 | 在自己组织下 fork，按自己的节奏合并上游 | 任意改，自己发版 | vLLM 的 `vllm-project/flash-attention`、`DeepGEMM`、`FlashMLA`、`FlashKDA`、`MSA`、`DeepSelect`、`tml-fa4`；SGLang 的 `sgl-project/DeepGEMM` |
| 装好后打补丁 | 不 fork，在镜像里给已安装的包打 diff | 临时改，等上游发版 | SGLang 在 Kimi K3 镜像里给 FlashInfer 0.6.15 打的补丁（2026-07-29 到 08-12） |
| 移植进引擎 | 把 kernel 源码复制进引擎的 `csrc` 或 kernel 包 | 完全归引擎 | vLLM 从 TensorRT-LLM 移植的 `minimax_reduce_rms_kernel.cu`；SGLang 改编自 vLLM 的 custom all-reduce |

Table: 引擎拿回外部实现的四种程度

vLLM v0.35.0 的 `cmake/external_projects/` 下一共 8 个外部项目：7 个指向 `vllm-project` 组织下的仓库，只有 `triton_kernels` 直接钉上游。三个多月前的 v0.28.0 还是 5 个和 3 个。下面先看一直维护分支的 FlashAttention，再看中途改过来的 DeepGEMM。

### 2. FlashAttention 分支里多了什么

> **vLLM 为什么对 FlashAttention 维护分支？**

vLLM v0.35.0 的 `vllm_flash_attn.cmake` 钉的是 `vllm-project/flash-attention` 的 `1b32c5c`（2026-11-18）。把这个提交和上游 Dao-AILab 的 main 放在一起看：

![vLLM 的 FlashAttention 分支与上游，以及 DeepGEMM 的两种钉法（提交图）](/img/in-post/operators-flowing-between-libraries-fork-vs-pin.svg)

**说明**：

- 上半部分是 FlashAttention。分支与上游最后的共同祖先停在 2026-05-27 的 `0bbb25a`。之后的三次同步（07-13、09-04、11-05）都是把一段上游改动压成一个非合并提交带进来，最近一次改了 108 个文件，+33942 / −7102 行。git 从此分不清上游的哪些提交已经在分支里，所以共同祖先一直不动；
- 分支独有 106 个非合并提交；
- 下半部分是 DeepGEMM，本章第 3 节讲。

分支里多出的东西分三类，每一类都是上游不会接、或者接了也不合时宜的：

**1、vLLM 专用的接口。** vLLM 源码里的 `vllm/vllm_flash_attn/flash_attn_interface.py` 是这个分支的 Python 接口，签名里有上游没有的参数：

```python title="vllm/vllm_flash_attn/flash_attn_interface.py：flash_attn_varlen_func 的签名（vLLM v0.35.0，节选）"
def flash_attn_varlen_func(
    q, k, v,
    max_seqlen_q, cu_seqlens_q, max_seqlen_k,
    cu_seqlens_k=None,  # only used for non-paged prefill
    seqused_k=None,
    ...
    block_table=None,
    ...
    # FA3 Only
    scheduler_metadata=None,
    num_splits: int = 0,
    # Version selector
    # !ref ver
    fa_version: int = DEFAULT_FA_VERSION,
    # !ref aux
    s_aux=None,
    # !ref cp +2
    cp_world_size=1,
    cp_rank=0,
    cp_tot_seqused_k=None,
    ...
):
```

节选省略了约二十个参数，前几个参数并到了一行。

**说明**：

- [`fa_version`](#ver) 在同一个入口里选 FA2、FA3、FA4 三代 kernel（[FA3](# "tip: FlashAttention 3：为 Hopper 重写的 FlashAttention，用到 TMA、warp 专用化与 FP8。FA2 是上一代通用版本，FA4 面向 Blackwell，用 CuTe DSL 写。") 等）；
- [`s_aux`](#aux) 是 attention sink（gpt-oss 一类模型每个 head 带一个可学习的 logit），2025-08-05 的「Upgrade FA3 for attention sink (#22313)」加入；
- [`cp_world_size` 等三个参数](#cp)服务 vLLM 的 [DCP](# "tip: Decode Context Parallel，解码上下文并行：把一个请求的 KV cache 按 token 切到多块卡上，attention 算完再合并各卡的部分结果。")；上游 2026-08-23 的 `hopper/flash_attn_interface.py` 里没有 `cp_world_size`，分支的同一个文件里出现 12 次。

**2、vLLM 的交付方式。** 分支有自己的 `CMakeLists.txt`（`project(vllm_flash_attn ...)`），由 vLLM 的 CMake 拉进来编成 `_vllm_fa2_C`、`_vllm_fa3_C`，安装到 `vllm/vllm_flash_attn/` 下；FA4 的 CuTe DSL 源码在安装时把 `flash_attn.cute` 的导入改写成 `vllm.vllm_flash_attn.cute`。这样用户另装一个上游的 `flash-attn` 包也不冲突。2026 年 7 月的几次提交把 FA2、FA3 的绑定迁到 PyTorch stable ABI，好让 vLLM 的 `check-torch-abi.py` 审计通过（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过这个审计）。

**3、vLLM 的节奏。** v0.35.0 之前一年里（2025-12-07 到 2026-12-07），`vllm_flash_attn.cmake` 的 `GIT_TAG` 改了 35 次，其中 3 次是回滚：2026-02 回滚 FA3 的 swizzle 优化、07-11 回滚 FA3 的 stable ABI 迁移、08-19 回滚 Gemma-4 的 FA4 FP8 kernel。**分支让 vLLM 按自己的节奏改 attention，出了问题自己回滚，不用等上游发版。**

代价也写在同一张图上：上游在分支之外继续前进，同步要靠人手合并或压缩同步。2026 年 5 月的三次合并上游（05-06）和 05-12 一次回滚上游改动（「Revert "expose num_splits for FA2 ..."」），都是同步的成本。

### 3. DeepGEMM：先钉上游，再改成分支

> **vLLM 对 DeepGEMM 先钉上游，为什么五个月后也改成了分支？**

DeepGEMM 在 vLLM 里的历史比 FlashAttention 短：

| 日期 | 提交 | DeepGEMM 从哪里来 |
|---|---|---|
| 2026-04-08 以前 | — | 用户自己安装 |
| 2026-04-08 | #37980 | 按上游 `deepseek-ai/DeepGEMM` 的提交从源码构建，装进 vLLM 的 wheel |
| 2026-08-12 | #52035 | 钉上游 `nv_dev` 分支的 `8b1392b`，v0.28.0 用的就是它 |
| 2026-09-15 | #56876 | 改钉 `vllm-project/DeepGEMM` 的 `dev` 分支，随 v0.30.0 发布 |
| 2026-10-06 | #48962 | 在分支里把 pybind11 绑定换成 `TORCH_LIBRARY`，每个 wheel 只编一份 `_C_extension.abi3.so` |

Table: vLLM 获取 DeepGEMM 的方式变了几次（提交日期）

**1、钉上游的 160 天：代价忍得住。** vLLM 不改 DeepGEMM 的 kernel，[《算子的放置判据》](/operator-placement-criteria.html)讲过，FP8 块量化 GEMM 的契约只有张量和 scale。不改 kernel 不等于没有负担，v0.28.0 的 `deepgemm.cmake` 用注释记下了 vLLM 钉上游付出的东西：

```cmake title="cmake/external_projects/deepgemm.cmake：按 Python 版本构建的原因与待办（vLLM v0.28.0，节选）"
  # Why per-Python: DeepGEMM's binding uses PYBIND11_MODULE, which links
  # private CPython symbols — a single `_C.abi3.so` is not viable today
  # (see #41476 / #41512 for the failed attempt).
  #
  # TODOs (tracked in vllm-project/vllm#42431):
  #   - Replace DeepGEMM's pybind11 binding with a TORCH_LIBRARY + shim
  #     binding (cf. vllm-flash-attention/csrc/common/pytorch_shim.h) to
  #     collapse to one `_C.abi3.so`. Needs either an upstream change or
  #     a maintained binding fork in vLLM.
```

**说明**：

- DeepGEMM 的 Python 绑定用 [pybind11](# "tip: 把 C++ 函数和类暴露给 Python 的头文件库。生成的 .so 直接调用 CPython 的 C API，所以绑定在哪个 CPython 版本上编，就只能在那个版本上加载（除非只用稳定 ABI）。")，链接 CPython 的私有符号，所以 vLLM 要为每个 Python 版本各编一份 `.so`。2026-05-01 试过改成一份跨版本的，第二天回滚（#41476 / #41512）；
- 不改绑定，ABI 审计也只能放行：`check-torch-abi.py` 的白名单上当时有一项 `third_party/deep_gemm/_C*.so`；
- 上游的 Python 接口变了，vLLM 在 `vllm/utils/deep_gemm.py` 里兜着：文件开头写着「Compatibility wrapper for DeepGEMM API changes」，每个函数用 `getattr(_dg, "fp8_gemm_nt", None)` 这样的方式探测，找不到就当不可用。

**2、改成分支：上游的新版本丢了两处移植。** 注释里写的两条出路，「等上游改」和「维护一个分支」，vLLM 一直没有选后一条。让它改主意的不是绑定，是 kernel：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：上游发 2.8.0 时，留在 nv_dev、直接升级、维护分支三种选择各得到什么（vLLM #56876）
flowchart TB
    NV["<b>8 月：钉上游 nv_dev 的 8b1392b（2.6.1）</b><br/>• 有 SM120 的移植<br/>• 有 H100 的 paged-MQA 移植<br/>• 这两处只在 nv_dev 上，不在 main 上"]
    REL["<b>9 月：上游发 2.8.0 正式版</b><br/>• 有新的 Mega MoE 调用约定<br/>• 没有上面两处移植"]
    A["<b>留在 nv_dev</b><br/>• 移植都在<br/>• 升不到 2.8.0"]
    B["<b>直接升到 2.8.0</b><br/>• 拿到新版本<br/>• 消费级 Blackwell 用不了<br/>• H100 上 MTP=3 的 decode 退回慢路径"]
    C["<b>维护分支：2.8.0 加 5 个提交</b><br/>• 新版本和两处移植都有<br/>• 代价：以后每次上游发版都要重新对齐"]
    NV --> REL
    REL --> A
    REL --> B
    REL -- "vLLM 选的" --> C
    classDef no fill:#eceff1,stroke:#607d8b
    classDef yes fill:#e8f5e9,stroke:#2e7d32
    class A,B no
    class C yes
```

**说明**：

- SM120 是消费级 Blackwell，paged-MQA 是 DeepSeek 稀疏注意力选 token 用的打分 kernel。两处移植都是 vLLM 的用户在用、而上游的发布线不带的；
- 分支一有，原来忍着的代价也有地方解决了：三周后绑定换成一份 abi3，不用再按 Python 版本逐个构建；到 v0.35.0，`check-torch-abi.py` 的白名单上也没有 DeepGEMM 了。兼容层 `deep_gemm.py` 还在，因为用户仍可以自己装一个别的版本；
- 分支建好以后改得很快：从 09-15 到 12-05，钉的提交改了 20 次，其中两次是回滚。v0.35.0 钉的 `44cba7d` 比上游 main 多 41 个提交，里面有 NVFP4 的 Mega MoE、CUDA Graph 重放的修复、GLM-5.3-Flash 用的 FP8 专家 kernel。

SGLang 更早就维护了分支，理由也不一样。它依赖的 `sgl-deep-gemm==0.2.9` 来自 `sgl-project/DeepGEMM`，头几个提交是「Support tvm-ffi interfaces」「Support Wheel Compilation」：先为了交付方式把绑定换成 TVM FFI（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过的跨语言接口，不依赖 CPython 的私有符号）、单独发 wheel，后来才加自己的 kernel。

| | vLLM v0.35.0 | SGLang v1.0.0 |
|---|---|---|
| 来源 | `vllm-project/DeepGEMM` 的 `44cba7d` | `sgl-project/DeepGEMM` 的 tag v0.2.9 |
| 比上游 main 多 | 41 个提交 | 78 个提交 |
| 交付 | 源码构建进 vLLM 的 wheel，一份 `_C_extension.abi3.so` | 单独的 wheel `sgl-deep-gemm==0.2.9`，TVM FFI 绑定 |
| 先为什么建分支 | 上游正式版丢了两处移植 | 换绑定、单独发 wheel |

Table: 两个引擎各自的 DeepGEMM 分支

**只差交付方式时，可以先钉上游，把代价记成待办；要的 kernel 上游不带，而且以后还会不断要改，就该维护分支。** DeepGEMM 在五个月里从前一种变成了后一种。

### 4. 临时拿回：补丁与移植

维护分支是长期的拿回。还有两种更轻、也更临时的做法。

**1、装好后打补丁。** SGLang 在 2026-07-29 加入 Kimi K3 镜像的提交（#32760）里，需要 FlashInfer 的 [CuTe DSL](# "tip: NVIDIA CUTLASS 4 提供的 Python 写 kernel 的方式：用 Python 描述 CuTe 的布局与分块，运行时 JIT 编译成 GPU 代码。") [MLA](# "tip: Multi-head Latent Attention，DeepSeek V2 起使用的 attention：K、V 先压成一个低维潜向量存进 KV cache，计算时再展开，KV cache 小得多。") decode 上下文并行，而当时钉的 0.6.15.post1 里没有。它没有 fork FlashInfer，而是在 `docker/Dockerfile` 里把一份 5639 行的 diff 打进已安装的 FlashInfer：

```dockerfile title="docker/Dockerfile：给已安装的 FlashInfer 打补丁（SGLang 提交 00e57d74f0 删除前的内容，节选）"
# Apply the FlashInfer CuTeDSL MLA decode-context-parallel runtime patch.
# Exclude tests because they are not included in the installed wheel.
COPY docker/kimi_k3/flashinfer-perkz-dcp-0.6.15.txt /tmp/flashinfer-perkz-dcp-0.6.15.txt
RUN FLASHINFER_DCP_PATCH=/tmp/flashinfer-perkz-dcp-0.6.15.txt && \
    FLASHINFER_SITE_PACKAGES="$(python3 -c '...')" && \
    ...
      patch --batch --forward --strip=1 --directory="${FLASHINFER_SITE_PACKAGES}" && \
    rm -rf /root/.cache/flashinfer /root/.cache/pip
```

节选省略了取 site-packages 路径的 Python 一行、去掉 diff 里测试文件的 `sed` 和 `--dry-run` 预检。

2026-08-12，FlashInfer 0.6.17 发布两天后，SGLang 的提交「Bump FlashInfer to 0.6.17 and remove Kimi K3 workarounds (#33997)」把升级和删除放在同一个提交里：删掉了这份补丁和一个 528 行的 `trtllm_gen_moe.py` 本地副本，合计删除 6496 行。提交说明没写删除的理由；升级与删除在同一个提交里，可以推断 0.6.17 已经包含这些改动（本文未逐行核对）。补丁活了 14 天：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：SGLang 给已安装的 FlashInfer 打补丁的 14 天（提交日期）
flowchart TB
    P0["<b>2026-07-29 打上补丁（#32760）</b><br/>• 钉 flashinfer 0.6.15.post1<br/>• Dockerfile：COPY diff → patch --dry-run → patch<br/>• 另带一份 528 行的 trtllm_gen_moe.py 副本"]
    P1["<b>补丁在位</b><br/>• 镜像里的 FlashInfer 不等于 PyPI 上的 0.6.15.post1<br/>• 升级 FlashInfer 会让 diff 对不上"]
    P2["<b>2026-08-12 升级并删除（#33997）</b><br/>• 钉 0.6.17<br/>• 删掉补丁与副本，共 6496 行"]
    P0 --> P1
    P1 -- "0.6.17 发布两天后" --> P2
```

**说明**：

- **补丁把一个版本号钉死在补丁上**：diff 只对 0.6.15 有效，升级 FlashInfer 之前必须先确认上游已经包含这些改动；`--dry-run` 预检的作用就是让对不上的补丁在构建镜像时失败，而不是在运行时；
- 补丁在位的这段时间，「SGLang 用的是 FlashInfer 0.6.15.post1」这句话不再准确：排查问题时，要拿镜像里实际安装的文件比对，而不是拿 PyPI 上的那个版本。

**2、移植进引擎。** 库里没有、也不打算有的变体，引擎直接拿源码。vLLM 2026-04-11 的提交「Porting the TRTLLM minimax_allreduce_rms kernels (#37045)」把 TensorRT-LLM 的一个 all-reduce + RMSNorm 变体复制进 `csrc`：MiniMax 模型对 Q、K 做 RMSNorm，而 TP 切分了 head 维度，方差要先跨卡 all-reduce。现在它在 `csrc/minimax_reduce_rms_kernel.cu`，命名空间还叫 `vllm::tensorrt_llm`。SGLang 也有同类的东西：`python/sglang/kernels/jit/csrc/kimi_k3/comm/ar_fusion.cuh` 是只给 Kimi K3 用的融合 all-reduce，残差加法或 RMSNorm 融在尾部。

**通用的融合 all-reduce + RMSNorm 沉进了 FlashInfer，只服务一个模型的变体留在引擎里**：同一类算子，按复用面分到两层。

> [!NOTE] Java 经验参照：给依赖打补丁、重定位包名
>
> Java 后端工程师处理过同样的选择：开源库有个 bug 或缺个功能，轻的做法是在 `pom.xml` 里钉一个版本等上游修；重一点是 fork 下来，发一个 `1.2.3-company.1` 到私有 Nexus；再重一点是用 Maven Shade 插件把整个依赖重定位到自己的包名下（`org.foo` → `com.mycorp.shaded.org.foo`），和用户可能另装的原版互不干扰。vLLM 把 FlashAttention 分支装到 `vllm/vllm_flash_attn/`、把 `flash_attn.cute` 的导入改写成 `vllm.vllm_flash_attn.cute`，就是同一个重定位。
>
> 对不上的是 ABI。Java 字节码跨 JVM 版本基本兼容，fork 一个库很少是为了「换一种二进制接口」；C++ 扩展要和 PyTorch 的 C++ 类布局对齐，vLLM 和 SGLang 的 DeepGEMM 分支都把 pybind11 绑定换掉了，改的是绑定和 ABI，不是 kernel。

### 5. 小结

- 拿回分四种程度：钉上游、维护分支、装好后打补丁、移植进引擎；vLLM v0.35.0 的 8 个外部项目里 7 个用自己组织下的仓库、1 个钉上游；
- FlashAttention 的分支装着 vLLM 专用的参数（`cp_world_size`、`s_aux`、`fa_version`）、自己的构建与 stable ABI 绑定，一年改 35 次钉的提交，代价是与上游的同步；
- DeepGEMM 先钉上游，付的是按 Python 版本构建、ABI 白名单与兼容层；上游的新版本丢了 vLLM 要的两处移植，第 160 天改成维护分支，绑定问题随后也在分支里解决；
- 补丁和移植是更临时、更局部的拿回：SGLang 的 FlashInfer 补丁活了 14 天，只服务一个模型的变体留在引擎里。

## 五、跨引擎复用：同一个库，两种钉法

> **vLLM 与 SGLang 钉了不同版本的 FlashInfer，同一个融合 kernel 在两个引擎里有什么不同？[^q4]**

### 1. 两个引擎的依赖与钉版本

把 vLLM v0.35.0 和 SGLang v1.0.0 依赖的几个算子库按库对齐：

![vLLM v0.35.0 与 SGLang v1.0.0 依赖同一组算子库的方式](/img/in-post/operators-flowing-between-libraries-pins.svg)

**说明**：

- 四个库没有一个钉得一样：PyTorch 差一个补丁版本，FlashInfer 差两个小版本，DeepGEMM 与 FlashAttention 各用各的分支；
- 中间的 FlashInfer 本身就是几次流动的终点：`trtllm_ar.py` 来自 TensorRT-LLM，`vllm_ar.py` 来自 vLLM，`deep_gemm.py` 写着「Imported and adapted from DeepGEMM」（2025-07-14 的「add prebuilt DeepGEMM kernels (#1209)」加入，预编译的 cubin 从 FlashInfer 的制品仓库按提交哈希下载）。DeepGEMM 于是在这张图里出现三次：vLLM 的分支、SGLang 的分支、FlashInfer 改编的一份；
- [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过，Python 原生扩展在一个环境里只能装一个版本，所以这两个引擎装不进同一个环境；钉版本这件事本身是[《依赖、构建与交付》](/dependencies-build-and-delivery.html)的内容。

### 2. 同一个 kernel，两份接入代码

两个引擎调用的是同一个 `flashinfer.comm.allreduce_fusion`，接入代码却各写各的：

| | vLLM v0.35.0 | SGLang v1.0.0 |
|---|---|---|
| 在哪里调用 | 编译 pass `AllReduceFusionPass` 把图里的 all-reduce + RMSNorm 换成自定义算子 | 模型层：`layernorm.py` 的 RMSNorm 里直接调 `flashinfer_allreduce_residual_rmsnorm` |
| 什么时候打开 | `-O2`、TP > 1、CUDA、capability 9.0 或 10.x、装了 FlashInfer | 用户传命令行参数 `--flashinfer-allreduce-fusion-backend`（如 `auto`、`trtllm`），默认不开；只接受 SM90 与 SM10x |
| 怎样确认 FlashInfer 有这个接口 | `hasattr` 检查 `allreduce_fusion` 与 `create_allreduce_fusion_workspace` | 同样检查两个函数，再用 `inspect.signature` 看有没有 `group`、`comm_backend`、`trigger_completion_at_end` 三个参数 |
| 大小上限 | 按 capability 与 TP 分表（H100、TP=2 为 64 MiB，Llama 3 8B 即 8192 个 token） | 按 `max_token_num` 创建工作区；本步超过 2048 个 token（`FUSE_ALLREDUCE_MAX_BATCH_SIZE`）不融合 |
| 输出写到哪里 | 原地：`norm_out=None` 时写回 `allreduce_in`，残差写回 `residual` | 新分配：`torch.empty_like` 出 `norm_out`、`residual_out` |
| 累加精度 `fp32_acc` | `True`（`FlashInferFusedAllReduceParams`）；FlashInfer 文档：只对 `trtllm` 后端生效，「Use FP32 accumulation for AllReduce」 | 也是 `True`：函数参数的默认值，RMSNorm 调用处不传 |
| one-shot / two-shot | `trtllm` 后端按 vLLM 自己的表 `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB` 选（H100 两卡 32 MiB 以内 one-shot），`mnnvl` 后端交给 FlashInfer | `use_oneshot=None`，交给 FlashInfer 选 |
| 条件不满足时 | 编译时：那个区间的图不替换 | 调用时：返回 `(None, None)`，调用方走不融合的路 |
| 为库的问题写的绕行 | 走 one-shot 路径（16 个 token 以内总走它）时把 `trigger_completion_at_end` 设为真，避免下一个 kernel 读到未写完的缓冲区出 NaN（注释指向 flashinfer#1223） | 子类 `_FixedTorchDistBackend` 修正 FlashInfer 的 `TorchDistBackend`：广播时把组内 rank 当成全局 rank 传 |

Table: 两个引擎接入 FlashInfer 融合 all-reduce 的代码对照

**说明**：

- one-shot 与 two-shot 是 all-reduce 的两种做法：one-shot 让每张卡把自己的整份数据推给所有对端、各自全量相加，一轮通信，适合小消息；two-shot 先 reduce-scatter（每张卡只负责加一段）再 all-gather（把各段拼回），两轮通信，但每张卡读写的总量小，适合大消息；
- **kernel 一份，调用参数两套**：one-shot 的阈值、大小上限、输出是原地还是新分配，两个引擎各选各的；
- 累加精度也曾经不同：SGLang v0.5.19 默认 `False`，到 v1.0.0 改成了 `True`，两边才一致。两卡时只把两个 bf16 相加一次，两种写法结果一样；四卡、八卡时 bf16 每加一次就舍入一次，低位就可能和 fp32 累加不同。**同一个库函数，默认值由各自的接入代码定，换引擎对数值时要先对参数**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 allreduce_fusion 的两条接入路径（H100，TP=2，Llama 3 8B）
flowchart TB
    subgraph VL["vLLM v0.35.0：编译期决定"]
        direction TB
        V1["<b>AllReduceFusionPass（编译期）</b><br/>• all_reduce + fused_add_rms_norm 换成一个自定义算子<br/>• 区间上限 min(64 MiB ÷ 8 KiB, 8192) = 8192 个 token"]
        V2["<b>call_trtllm_fused_allreduce_norm（运行期）</b><br/>• get_fi_ar_workspace：FlashInfer 原版 TorchDistBackend<br/>• 本步 ≤ 32 MiB 用 one-shot，否则 two-shot<br/>• fp32_acc=True，norm_out=None：结果写回输入"]
        V1 --> V2
    end
    subgraph SG["SGLang v1.0.0：调用时决定"]
        direction TB
        S1["<b>RMSNorm.forward_with_allreduce_fusion</b><br/>• 用户先开了 --flashinfer-allreduce-fusion-backend<br/>• 本步 ≤ 2048 个 token 才进来<br/>• max_token_num = max(本步 token 数, 2048)"]
        S2["<b>flashinfer_allreduce_residual_rmsnorm</b><br/>• ensure_workspace_initialized：_FixedTorchDistBackend<br/>• use_oneshot=None：交给 FlashInfer 选<br/>• fp32_acc=True，empty_like 新分配两个输出"]
        S1 --> S2
    end
    K["<b>flashinfer.comm.allreduce_fusion（FlashInfer）</b><br/>• pattern=kARResidualRMSNorm，trtllm 后端<br/>• 一个 kernel 做 all-reduce、加残差、RMSNorm"]
    V2 --> K
    S2 --> K
```

| 本步 token 数 | 输入张量 | vLLM v0.35.0 | SGLang v1.0.0（打开融合后） |
|---|---|---|---|
| 16 | 128 KiB | 融合，one-shot，`trigger_completion_at_end=True` | 融合，FlashInfer 选 one-shot |
| 2048 | 16 MiB | 融合，one-shot（16 ≤ 32 MiB） | 融合，FlashInfer 选 one-shot（2048 × 4096 × 2 × 2 × 2 B = 64 MiB ≤ 512 MiB） |
| 8192 | 64 MiB | 融合，two-shot（64 > 32 MiB） | 不融合：8192 > 2048，走普通 all-reduce 加 RMSNorm |

Table: 同一步 token 数在两个引擎里的走法（H100，TP=2，Llama 3 8B，每个 token 4096 × 2 B = 8 KiB）

**说明**：

- vLLM 的门槛在编译期：`is_applicable_for_range` 只对上限 ≤ `max_token_num` 的编译区间替换，8192 来自 64 MiB ÷ (4096 × 2 B) 和 H100 上 `vllm serve` 的默认 `max_num_batched_tokens` 8192 取小；one-shot 的 32 MiB 是 `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB[90][2]`；
- SGLang 的门槛在调用时：`flashinfer_ar_fusion_applies` 要求本步 token 数 ≤ 2048，one-shot 交给 FlashInfer 的 `_should_use_oneshot`，它按 token 数 × hidden × 2 × world size × 2 B 估通信量，TP=2 时 ≤ 512 MiB 就选 one-shot（源码注释说这组阈值是在 B200 上测的）；
- **同一个 kernel，8192 个 token 的预填充块在 vLLM 里是一次 two-shot 融合，在 SGLang 里是两个 kernel**；排查两边性能差异时，先按本步 token 数查这张表，再去比 kernel。

SGLang 那个子类的文档字符串把两处问题都写清了：

```python title="python/sglang/srt/layers/flashinfer_comm_fusion.py：给 FlashInfer 的通信后端打的补丁（SGLang v1.0.0，节选）"
class _FixedTorchDistBackend(TorchDistBackend):
    """Workaround for FlashInfer TorchDistBackend issues.

    1. bcast fix: TorchDistBackend.bcast passes the in-group rank
       directly as `src` to broadcast_object_list, which expects a
       global rank.
    2. Graph-capture fix: initialize with NCCL device_group (so
       the backend derives correct device_idx / GPU mapping), but
       broadcast via GLOO cpu_group (to avoid NCCL collectives
       that interfere with CUDA graph capture).
    """
```

**说明**：

- 第 1 条是 FlashInfer 的 bug：组内 rank 和全局 rank 只在进程组恰好是从 0 开始的全体 rank 时相同，否则 `broadcast_object_list` 的 `src` 指错进程；
- 第 2 条是两边的约定不合：FlashInfer 的后端用 NCCL 组广播，而 SGLang 要在 CUDA Graph 捕获期间做这件事，只能走 GLOO 的 CPU 组；
- 这两处修正留在 SGLang 里，vLLM 用的是 FlashInfer 原版的 `TorchDistBackend`（`flashinfer_all_reduce.py` 里 `TorchDistBackend(group=group)`，传的是 vLLM 的 TP CPU 组）。**同一个 kernel 被两个引擎复用，kernel 只有一份，可接入代码、绕行和对 bug 的认知各有一份。**

### 3. 钉不同版本的后果

SGLang v1.0.0 钉 0.7.4（11-11），vLLM v0.35.0 钉 0.7.6.post1（12-03）。在融合 all-reduce 的 kernel 头文件和 Python 接口上（`trtllm_allreduce_fusion.cuh`、`trtllm_ar.py`、`allreduce.py`），0.7.6.post1 比 0.7.4 多两个功能上的提交，都在 11-16 合入 main：

1. #9379 修 lamport 缓冲区清零的大小。工作区里有一格记着「上一轮写了多少，这一轮要清回空值多少」，原来按写入方的数据类型记元素个数。同一个工作区先后跑 fp32 和 bf16 的 kernel 时，单位对不上，就会少清一半、读到旧数据。修完统一按 2 字节一格记；
2. #3850 给 MNNVL 后端加了分组 FP8 的融合模式：归一化之后直接量化成 FP8，每组一个 scale。

第一处错用数字看很直观。上一轮写了 8 个 fp32，共 32 字节；格子里记的是 8，下一轮的 bf16 kernel 把它当成 8 个 bf16，只清了 16 字节：

| 字节 | 0–15 | 16–31 |
|---|---|---|
| 上一轮写入（8 个 fp32） | 写了 | 写了 |
| 旧代码清零：8 × 2 = 16 字节 | 空 | **还是旧数据** |
| 新代码清零：格子里记 16（每格 2 字节），16 × 2 = 32 字节 | 空 | 空 |

Table: lamport 缓冲区清零的大小按什么单位记（以 8 个 fp32 为例）

接收方靠「不再是空」判断对端写完了没有，没清掉的旧数据会被当成新数据收下。两个引擎平常都只用一种数据类型，Python 接口也会拦住类型不符的调用，所以碰不到这个错；自己直接调底层函数时才会碰到。

FlashInfer 的每个小版本各有一条从 main 分出的发布分支，补丁版本发在分支上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FlashInfer 0.7.4 与 0.7.6.post1 在提交图上的位置（提交日期）
flowchart TB
    M0["<b>main：e5eda93（11-05）</b>"]
    M1["<b>main：#9379、#3850（11-16）</b><br/>• 修 lamport 清零的大小<br/>• MNNVL 后端加分组 FP8"]
    M2["<b>main：d91cc6c（11-20）</b>"]
    M3["<b>main：#9949（11-26）</b><br/>• 清零的偏移改用 64 位计算"]
    M4["<b>main：ad03a35（12-03）</b>"]
    R4["<b>0.7.4 发布分支</b><br/>• v0.7.4（11-11）<br/>• 三个提交都不含<br/>• SGLang v1.0.0 钉在这里"]
    R6["<b>0.7.6 发布分支</b><br/>• v0.7.6（11-25）到 post1（12-03）<br/>• 含 #9379、#3850，不含 #9949<br/>• vLLM v0.35.0 钉 post1"]
    R7["<b>0.7.7 发布分支</b><br/>• 三个提交都含"]
    M0 --> M1 --> M2 --> M3 --> M4
    M0 -- "分出" --> R4
    M2 -- "分出" --> R6
    M4 -- "分出" --> R7
```

**说明**：

- 0.7.6.post1 比 #9949 进 main 晚七天发版，却不含它：发布分支 11-20 就分出去了，之后只挑了一部分提交过去。**版本号和发版日期都说明不了含哪些提交**，要按提交图查；
- 查法：在 FlashInfer 的完整克隆里跑 `git merge-base --is-ancestor e4e029deb v0.7.6.post1`，退出码 0 表示包含、1 表示不含。挑到发布分支上的提交哈希会变，所以退出码是 1 时，再在 `git log v0.7.6.post1` 里按 PR 号搜一遍；
- 改钉版本前列出这几个文件上新增的提交：`git log v0.7.4..v0.7.6.post1 -- <几个文件>`。本节开头那两个提交就是这样列出来的。

两个引擎升 FlashInfer 都不是一次成功的：

| 引擎 | 日期 | 事件 |
|---|---|---|
| SGLang | 2026-05-13 / 05-14 | 升到 0.6.11.post1，第二天回滚（「revert flashinfer 0.6.11 bumps」），05-15 再升 |
| SGLang | 2026-07-17 | 升到 0.6.15（「Bump FlashInfer to 0.6.15 and revert regressions」），当天整体回滚；07-22 改升 0.6.15.post1 |
| SGLang | 2026-08-12 | 升到 0.6.17，同时删掉 Kimi K3 的补丁（第四章） |
| vLLM | 2026-02-15 / 02-20 | 融合 all-reduce 在 DeepSeek V3 NVFP4 上出错，先关掉；升 0.6.3 → 0.6.4 后重新打开（第七章） |

Table: 两个引擎升级 FlashInfer 时的回滚与绕行（2026 年）

**共享一个库，两个引擎都在等同一个上游；可升级的节奏、踩到的问题、写的绕行各是各的。**

### 4. 按 kernel 分发

SGLang v1.0.0 还准备了一种复用方式：不装一个库，只按 kernel 下载。FlashAttention 3 的 kernel 可以从 Hugging Face 的 [kernel hub](# "tip: Hugging Face 上专门存放预编译 kernel 的仓库，配合 Python 包 kernels 使用：get_kernel 按仓库名和版本下载与本机 PyTorch、CUDA 匹配的构建产物并导入。") 加载，但默认配置不走这条路：

- `python/pyproject.toml` 的必装依赖里有 `kernels>=0.14.1,<0.15`，`[tool.kernels.dependencies]` 登记了 `"kernels-community/sgl-flash-attn3" = 1`；
- `python/sglang/kernels/ops/attention/flash_attention_v3.py` 的 `_load_fa3_kernels` 先看环境变量 `SGLANG_USE_SGL_FA3_KERNEL`，它在 `environ.py` 里默认是 True，直接用 pip 包 `sgl-fa3==0.1.0` 里编好的实现。设成 0 才去 kernel hub：`SGLANG_CACHE_DIR`（默认 `~/.cache/sglang`）下有锁文件 `kernels.lock` 时用 `load_kernel` 从本地缓存加载，没有就 `get_kernel(SGL_FA3_KERNEL_REPO, revision="v1")` 下载；加载抛出任何异常都回退到 `sgl-fa3`；
- 调用时还包了一层 `_call_fa3_kernel`：带 `out` 参数调用，报「unexpected keyword argument 'out'」就去掉 `out` 再调一次，兼容不同版本的 kernel 签名。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：SGLang v1.0.0 加载 FlashAttention 3 kernel 的路径
flowchart TB
    A["<b>第一次调用 FA3</b><br/>• flash_attn_with_kvcache 或 flash_attn_varlen_func<br/>• _load_fa3_kernels 带 @cache_once：每个进程只解析一次<br/>• 先读环境变量 SGLANG_USE_SGL_FA3_KERNEL"] --> E{"变量为真"}
    E -- "是（默认）" --> SGL["<b>sgl_fa3</b><br/>• sgl-fa3==0.1.0 包里编好的 FA3"]
    E -- "设成 0" --> HUB["<b>从 kernel hub 加载</b><br/>• 有 kernels.lock：load_kernel 按锁文件读本地缓存<br/>• 没有：get_kernel(repo, revision=#quot;v1#quot;) 下载<br/>• repo：kernels-community/sgl-flash-attn3"]
    HUB -- "抛任何异常" --> SGL
    HUB -- "加载成功" --> CALL["<b>_call_fa3_kernel(kernel, ..., out=out)</b><br/>• 不认 out 参数：去掉 out 再调一次"]
    SGL --> CALL
```

**说明**：

- **默认部署里 hub 这条路不执行**：`kernels` 包装了、依赖也登记了，FA3 仍来自 `sgl-fa3`。要换成 hub 上的版本，启动前设 `SGLANG_USE_SGL_FA3_KERNEL=0`；
- 回退接住的是 `except Exception`：没联网、锁文件对不上、hub 上没有匹配本机 PyTorch 与 CUDA 的构建，结果都一样，打一条警告后用 `sgl-fa3`。设了 0 却怀疑没生效时，在日志里搜「Rollback to implementation from sgl-fa3」，警告里带着锁文件路径和异常原文；
- 选择只在进程里第一次调用时做一次，结果被 `@cache_once` 缓存；之后改环境变量不影响正在运行的进程。

按 kernel 分发让复用的粒度从「一个库」变成「一个 kernel」：一个引擎可以只取 FA3，不装整个 FlashAttention；代价是每个 kernel 各有一个版本，签名差异要像 `_call_fa3_kernel` 这样逐个兜住。三种接入方式各适合什么，是[《依赖、构建与交付》](/dependencies-build-and-delivery.html)的内容。

### 5. 小结

- vLLM 与 SGLang 依赖的四个库没有一个钉得一样；DeepGEMM、FlashAttention 连来源都不同；
- 同一个 `allreduce_fusion`，两个引擎各写接入代码、各做能力探测、各绕各的库问题；
- 钉不同版本，同一个函数里的代码不同：0.7.6.post1 比 0.7.4 多一处缓冲区清零的修复和一种 FP8 模式；两边升级 FlashInfer 都有回滚。

## 六、下沉到框架：PyTorch 吸收的算子

> **框架吸收一个算子之后，上层原来的实现该怎么处理？[^q5]**

### 1. torchtitan 的 RMSNorm

训练侧最清楚的例子是 torchtitan 的 RMSNorm。它在 torchtitan 的 git 历史里经过了四个阶段：

| 日期 | 仓库 | 提交 | RMSNorm 在哪里 |
|---|---|---|---|
| 2024-03-27 | PyTorch | #121364 | PyTorch 加入 `nn.RMSNorm`（v2.4.0），实现是原语组合（`CompositeImplicitAutograd`） |
| 2024-06-13 | torchtitan | #404 | torchtitan 启用自己的 Triton 融合 RMSNorm（`torchtitan/models/norms.py`），还有一个编译版本 |
| 2025-02-06 | torchtitan | #826 | 删除自己的 `fused_rmsnorm`，10 个文件、369 行 |
| 2025-03-19 | torchtitan | #985 | 换成 PyTorch 原生的 `nn.RMSNorm`，删掉自己的实现 |
| 2025-04-17 | torchtitan | #1115 | 删除 `norm.py` 与配置里的 `norm_type`：提交说明写着它们是「`nn.RMSNorm` 还不存在时引入的」 |
| 2025-07-18 | PyTorch | #153666 | PyTorch 加入 CUDA 上的融合 kernel `_fused_rms_norm`（v2.9.0），提交说明给的数字是比未融合实现快约 9 倍 |

Table: torchtitan 的 RMSNorm 沉到 PyTorch 的经过（提交日期）

2025-03-19 那次切换的提交说明里附了一组对比（Llama 8B，固定种子）：切换前每秒 5233 个 token，切换后 5173 个，慢了约 1.1%。torchtitan 接受了这个差距，因为它的目标是只用 PyTorch 原生组件；四个月后 PyTorch 的 `_fused_rms_norm` 进来，torchtitan 一行不改就拿到了融合 kernel。**下沉到框架的前提是框架的公开接口先存在，性能可以晚到**。

### 2. 框架吸收算子时契约不变

PyTorch 吸收这个 kernel 的方式，和 vLLM 接入 FlashInfer 一样带着回退。`nn.RMSNorm` 调的公开算子 `rms_norm` 签名没变，它在 C++ 里按条件转给 `_fused_rms_norm`，条件不满足就走原来的原语组合：

```cpp title="aten/src/ATen/native/layer_norm.cpp：rms_norm_symint（PyTorch v2.14.0，节选）"
Tensor rms_norm_symint(const Tensor& input, c10::SymIntArrayRef normalized_shape,
    const std::optional<Tensor>& weight_opt, const std::optional<double> eps) {
  ...
  // composite fallback for channels last
  // !ref cl +3
  if (input.suggest_memory_format() == c10::MemoryFormat::ChannelsLast ||
      input.suggest_memory_format() == c10::MemoryFormat::ChannelsLast3d) {
    return std::get<0>(rms_norm_composite(input, ..., weight_opt, eps));
  }
  // composite fallback for complex datatypes
  if (input.is_complex()) {
    return std::get<0>(rms_norm_composite(input, ..., weight_opt, eps));
  }
  // !ref dt +3
  if (weight_opt.has_value() && weight_opt.value().defined() &&
      weight_opt.value().dtype() != input.dtype()) {
    ...
    return std::get<0>(rms_norm_composite(input, ..., weight_opt, eps));
  }
  ...
  // !ref fused
  return std::get<0>(at::_fused_rms_norm(input, ..., weight_opt, eps));
}
```

节选省略了输入检查、MPS 的分支和 `normalized_shape` 的类型转换（写作 `...`），签名与条件按排版折了行。

torchtitan 的 Llama 3 8B 训练里，RMSNorm 的输入是 `[1, 8192, 4096]` 的 bf16、普通连续布局，权重也是 bf16（torchtitan v0.3.0 的 `mixed_precision_param` 默认 `bfloat16`，FSDP 分片时参数以 bf16 参与计算）。拿它和另外两种输入走一遍这几个分支：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rms_norm_symint 对三种输入的分支（PyTorch v2.14.0）
flowchart TB
    IN["<b>torch.nn.functional.rms_norm(x, (4096,), w)</b>"] --> C1{"channels-last 或复数"}
    C1 -- "是" --> FB["<b>rms_norm_composite</b><br/>• pow、mean、add、rsqrt、mul 几个原语<br/>• 例：复数输入"]
    C1 -- "否" --> C2{"权重与输入 dtype 相同"}
    C2 -- "不同" --> FB2["<b>rms_norm_composite</b><br/>• 例：x 是 bf16，w 留在 fp32"]
    C2 -- "相同" --> FU["<b>at::_fused_rms_norm</b><br/>• 一个融合 kernel，另返回 rstd<br/>• 例：torchtitan 的 [1, 8192, 4096] bf16，w 也是 bf16"]
```

**说明**：

- [channels-last 布局](#cl)、复数、[权重与输入数据类型不同](#dt)三种情况，退回 `rms_norm_composite`，也就是 v2.4 起一直在的原语组合；最后才[调融合 kernel](#fused)；
- 这和第二章 vLLM 第一版融合算子的结构一样：**新实现接管它能处理的情况，旧实现留下兜底，对外的契约（`rms_norm` 的 schema）不变**；
- `_fused_rms_norm` 多返回一个 `rstd` 留给反向，是[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)讲过的训练契约，这里不展开。

### 3. PyTorch 吸收的其他算子

同样的事在 PyTorch 里发生过多次：

| 算子 | 原来在哪里 | 进入 PyTorch | 上层的变化 |
|---|---|---|---|
| FlashAttention | Dao-AILab 的独立库 | 2022-09-09 把源码复制进 ATen（`aten/src/ATen/native/transformers/cuda/flash_attn/`）；2025-02-26 改成 `third_party/flash-attention` 子模块，删除 5749 行复制的代码（v2.7.0） | SDPA 的 FlashAttention 后端；PyTorch v2.14.0 的子模块钉上游 `14c3779`，不维护自己的分支 |
| FlexAttention | 新写，由 `torch.compile` 生成 Triton kernel | 2024-07-16 公开 API（v2.5.0） | torchtitan v0.3.0 语言模型的默认 attention |
| fused AdamW | Apex、TE 各有自己的 `FusedAdam` | 2023-02-01「Implement fused adamw」（v2.0.0） | Megatron-LM 的优化器在 TE、Apex、PyTorch 之间三级回退，最后一级是 PyTorch 的 |
| RMSNorm | 训练框架各自实现 | 2024-03-27 `nn.RMSNorm`（v2.4.0），2025-07-18 融合 kernel（v2.9.0） | torchtitan 删掉自己的 |

Table: 被 PyTorch 吸收的几个算子（提交日期与首个包含它的版本）

FlashAttention 一行值得多看一眼：PyTorch 自己经历了从「复制进来」到「引用上游」的转变。复制的那两年半里，上游的修复要手工搬进 ATen；改成子模块之后，升级就是改一个提交指针，代价是 CUDA Graph 下随机数的处理和原来的实现不一样了，为了兼容留下一个没用的 `offset` 值（提交说明里列为「Sticky points」）。和第四章的 vLLM 正好相反：**vLLM 为了改动自由维护分支，PyTorch 为了少维护放弃了复制**，两者要的东西不同。

### 4. 小结

- torchtitan 的 RMSNorm 先删掉自己的 Triton kernel、接受约 1.1% 的吞吐差距改用 `nn.RMSNorm`，四个月后 PyTorch 的融合 kernel 让它不改代码就补回来；
- 框架吸收算子时公开契约不变，融合 kernel 接管能处理的情况，原语组合留作回退；
- PyTorch 对 FlashAttention 从复制改成子模块，和 vLLM 维护分支是两个方向的取舍。

## 七、下沉与上浮的判据和代价

> **一个算子下沉之后出了回归，由谁来承担、怎样止血？[^q6]**

### 1. 下沉的四条判据

前面几章的例子可以归成四条判据。每一条都对应一个能在仓库历史里查的问题：

| 判据 | 在仓库里查什么 | 指向下沉 | 指向留在引擎 |
|---|---|---|---|
| 复用面 | 别的引擎、框架里有没有同一个计算的实现或调用 | 融合 all-reduce + RMSNorm：TensorRT-LLM、SGLang、vLLM 都要 | MiniMax 的 Q、K all-reduce + RMSNorm：只有一个模型用 |
| 接口稳定度 | 契约里有没有引擎私有状态；接口最近改了几次 | PagedAttention 的读路径：块表作为显式参数 | custom all-reduce：CUDA Graph 捕获时要回调引擎的进程组 |
| 迭代速度 | 引擎对它的改动频率；需要等上游几次发版 | bf16 GEMM：引擎从不改 cuBLAS | FlashAttention：一年改 35 次钉的提交；DeepGEMM：改成分支后不到三个月改了 20 次 |
| 谁承担回归 | 出问题时谁能修 kernel、谁能关开关 | 库团队修 kernel，引擎保留开关和回退（本章第 3 节） | 引擎没有回退、又不能等上游时 |

Table: 下沉的四条判据与本文的例子

四条判据和[《算子的放置判据》](/operator-placement-criteria.html)的六条是同一组观察换了时间视角：放置判据问「现在该在哪层」，这四条问「什么时候该挪」。复用面变大、接口稳定下来，就该往下挪；迭代速度变快，或者下层承担不了回归，就该往回拿。

拿两个真实的选择，逐条套这四条判据。

**例子一：2025 年 7 月，vLLM 要不要改用 FlashInfer 的融合 all-reduce + RMSNorm。**

- 复用面：TensorRT-LLM 写了它，FlashInfer 06-18 移植、06-30 随 v0.2.7 发布，SGLang 07-02 已经接入。不止一个使用方；
- 接口稳定度：契约是张量加一个工作区，进程组只在创建工作区时用一次，不碰引擎的录图流程（第三章第 4 节）；
- 迭代速度：vLLM 要改的是上限和匹配模式，这些在 vLLM 自己的 pass 里；kernel 本身不需要 vLLM 改；
- 谁承担回归：FlashInfer 修 kernel；vLLM 保留自己的两个 kernel，出问题能关掉；
- 结论：**下沉，但保留回退、先做成可选**。这正是 #20691 的做法，215 天后才默认打开。

**例子二：2026 年 4 月，MiniMax 的 Q、K 做 RMSNorm 前要先跨卡 all-reduce 方差，这个 kernel 放哪。**

- 复用面：只有 MiniMax 一族模型需要（经 `layers/minimax_rms_norm/rms_norm_tp.py` 调用）；
- 接口稳定度：schema 是 `minimax_allreduce_rms_qk(Tensor qkv, Tensor norm_weight_q, Tensor norm_weight_k, Tensor workspace, int q_size, int kv_size, int rank, int nranks, float eps)`，输入是这个模型 QKV 投影拼在一起的输出，`q_size`、`kv_size` 是本卡上 Q、K 各占多宽，契约和模型的注意力结构绑在一起；
- 迭代速度：跟着模型走，模型改结构它就得改；
- 谁承担回归：只有 vLLM 自己会用，库团队没有理由维护；
- 结论：**留在引擎，从 TensorRT-LLM 移植源码**。#37045 把 863 行的 `minimax_reduce_rms_kernel.cu` 复制进 `csrc/`。

两个例子的计算看起来很像，都是「跨卡归约 + RMSNorm」，结论却相反：**决定放在哪的不是算的是什么，而是有几个使用方、契约里带不带引擎或模型的私有信息**。

### 2. 上浮的理由

第四章的例子里，引擎拿回外部实现的理由有四种：

1. **打补丁**：要上游没有、或者上游不会接的改动。vLLM FlashAttention 分支里的 `cp_world_size`、`s_aux`；SGLang 给 FlashInfer 0.6.15 补的 MLA decode 上下文并行；
2. **钉提交**：要一个上游没有发版的状态。vLLM 先是钉 DeepGEMM `nv_dev` 分支上的提交；上游的正式版丢了其中两处移植之后，改成在自己的分支上把它们补到正式版上；
3. **发版节奏**：要按引擎的节奏改，出问题自己回滚。vLLM 一年里改 35 次 FlashAttention 的钉的提交，3 次是回滚；
4. **交付方式**：要和引擎的构建、ABI、包名一致。vLLM 把 FlashAttention 与 FlashMLA 的绑定迁到 stable ABI；SGLang 把 DeepGEMM 换成 TVM FFI 绑定、改名 `sgl-deep-gemm`。

前三条是改代码的理由，第四条只是改交付。只为第四条维护分支，代价和收益最不对称：vLLM 对 DeepGEMM 的绑定问题一直记在待办里，等到第二条理由出现、分支本来就要建了，才顺手解决。

### 3. 三种代价

无论往哪个方向挪，都会付出下面三种代价：

| 代价 | 本文的例子 | 量级 |
|---|---|---|
| 双份维护 | vLLM 的 custom all-reduce 在 vLLM、SGLang、FlashInfer 各有一份；融合 all-reduce 下沉后 vLLM 仍维护自己的两个 kernel 作回退 | 每份各修各的 bug；SGLang 的 custom all-reduce 799 行，vLLM 的 364 行（[《算子的放置判据》](/operator-placement-criteria.html)） |
| 版本错配 | vLLM 钉 FlashInfer 0.7.6.post1、SGLang 钉 0.7.4；FlashAttention 分支与上游的共同祖先停在 05-27 | 同一个函数在两个引擎里能力不同；分支最近一次同步 +33942 / −7102 行 |
| 跨仓库调试 | vLLM 为 flashinfer#1223 写的 PDL 完成时机绕行；SGLang 的 `_FixedTorchDistBackend` | 现象在引擎里，原因在库里，修复要等库发版、引擎改钉版本 |

Table: 下沉与上浮的三种代价

跨仓库调试最典型的一次，是 vLLM 在 DeepSeek V3 NVFP4 上遇到的问题。融合 all-reduce 在 2026-02-11 默认打开，四天后发现这个组合出错。vLLM 先在引擎这一侧止血，按模型和量化格式关掉默认值：

```python title="vllm/model_executor/models/config.py：DeepseekV3ForCausalLM.verify_and_update_config（vLLM 提交 23d825aba1，2026-02-15，节选）"
class DeepseekV3ForCausalLM(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Disable AR-RMS-Quant fusion for DeepSeekV3 in NVFP4"""
        # TODO: https://github.com/vllm-project/vllm/issues/34395
        ar_rms_enabled = vllm_config.compilation_config.pass_config.fuse_allreduce_rms
        nvfp4 = vllm_config.model_config.is_nvfp4_quantized()

        # Disable by default, warn if manually enabled:
        # !ref off +2
        if ar_rms_enabled is None and nvfp4:
            vllm_config.compilation_config.pass_config.fuse_allreduce_rms = False
        # !ref warn +4
        if ar_rms_enabled and nvfp4:
            logger.warning(
                "Allreduce-rms fusion broken for DeepSeekV3 with NVFP4 quant,"
                "see https://github.com/vllm-project/vllm/issues/34395.")
```

节选省略了与 DeepSeek V3.2 有关的子类和一行注释（「disable AR-rms-fp4 fusion for DSv3+」），`logger.warning` 的右括号并到了上一行。

**说明**：

- 用户没有显式设置时[关掉默认](#off)，用户显式打开时[只打警告](#warn)：止血不剥夺用户的选择；
- 五天后（02-20）的提交「Bump Flashinfer Version and Re-enable DeepSeek NVFP4 AR+Norm Fusion (#34899)」把 `flashinfer-python` 从 0.6.3 升到 0.6.4，同时删掉这段代码；
- 回归由两边分担：**库团队修 kernel 并发版，引擎团队负责发现、关开关、改钉版本、再打开**。引擎能这样止血，靠的是第二章说的那条一直没删的回退路径：关掉融合，图里就回到 all-reduce 加 RMSNorm 两步。

### 4. 判定流程

把判据和代价合成一个流程，用在「一个算子该不该挪」上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个算子该下沉、留在引擎还是拿回来的判定流程
flowchart TB
    A["<b>一个在引擎里的算子</b>"] --> B{"契约里还有引擎私有状态吗"}
    B -- "有" --> B2["<b>先拆状态</b><br/>• 改成显式参数，或初始化时传一次<br/>• 拆不开就留在引擎"]
    B -- "没有" --> C{"有第二个使用方吗"}
    C -- "没有" --> E1["<b>留在引擎</b><br/>• 例：MiniMax 的 all-reduce + RMSNorm"]
    C -- "有" --> D{"引擎还要频繁改它吗"}
    D -- "要" --> F["<b>库里放一份，引擎维护分支</b><br/>• 例：FlashAttention 的 vllm-project 分支"]
    D -- "不要" --> G["<b>下沉</b><br/>• 引擎接入并保留回退<br/>• 基准站住后默认打开"]
    G --> H{"回退路径长期没人走了吗"}
    H -- "是" --> I["<b>删掉引擎自己的</b><br/>• 例：Delete PagedAttention"]
    H -- "否" --> J["<b>保留回退</b><br/>• 例：custom all-reduce 与 fused_add_rms_norm"]
```

**说明**：

- 第一问是状态：带着引擎私有状态的算子沉下去，代价最高（[《算子的放置判据》](/operator-placement-criteria.html)）；融合 all-reduce 能下沉，是因为进程组在工作区创建时传一次；
- 第三问决定「下沉」还是「放一份到库里、但引擎维护分支」：两者的代码都在领域库那一层，差别在谁决定什么时候改；
- 最后一问决定什么时候删：回退路径还承担着某个平台、某种配置，或者是出了回归时止血的那条路，就不删。

### 5. 一次迁移的完整步骤：all-reduce + RMSNorm 从 vLLM 的 kernel 迁到 FlashInfer

判据回答「该不该挪」，挪的时候还有一串具体的活。vLLM 对融合 all-reduce 的那一段，从接入到默认打开，正好把这串活做全了，只差最后的删除：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：把 all-reduce + RMSNorm 从 vLLM 自己的 kernel 迁到 FlashInfer 的五步（vLLM 的真实提交）
flowchart TB
    M1["<b>① 判断何时迁（2025-07）</b><br/>• 四条判据过关（本章第 1 节例子一）<br/>• 库已发布带它的版本，目标硬件能用（FlashInfer #1249）"]
    M2["<b>② 接口适配（#20691、#33985）</b><br/>• 注册自定义算子，写明改写哪些参数<br/>• 新旧参数逐个对应，原地语义保持不变<br/>• 导入时探测库里有没有这个接口"]
    M3["<b>③ 双实现对拍（#20691 起，基准 #24248）</b><br/>• 单测：融合与不融合的输出逐元素比<br/>• 端到端：数替换了几处<br/>• 基准：两条路径在自己的形状上比时间"]
    M4["<b>④ 切换开关（#34299、#34392、#34899）</b><br/>• 配置项三态：未设、开、关<br/>• 优化级别给默认值，按模型能关"]
    M5["<b>⑤ 删除旧实现（还没到）</b><br/>• 旧 kernel 不只是回退，还是别的配置的主实现<br/>• 删除条件：它只剩回退这一个角色"]
    M1 --> M2
    M2 --> M3
    M3 -- "可选阶段：215 天" --> M4
    M4 -. "条件满足才走" .-> M5
```

**① 判断何时迁。** 本章第 1 节例子一套过了四条判据。除此之外还要三个工程上的前提：库发了能钉住的版本（v0.2.7，06-30）；目标硬件在库的支持范围里（07-14 起 H100 可用）；在引擎自己的形状上有收益。前两个在 07 月就满足了，第三个靠后面的对拍和基准慢慢证明。

**② 接口适配。** 旧实现是 vLLM 的两个算子，新实现是 FlashInfer 的一个 Python 函数，中间要一层适配。vLLM 把它注册成自己的自定义算子：

```python title="vllm/compilation/passes/fusion/allreduce_rms_fusion.py：注册融合算子（vLLM v0.35.0，节选）"
direct_register_custom_op(
    op_name="flashinfer_trtllm_fused_allreduce_norm",
    op_func=call_trtllm_fused_allreduce_norm,
    # !ref mut +7
    mutates_args=[
        "allreduce_in",
        "residual",
        "norm_out",
        "quant_out",
        "scale_out",
    ],
)
```

**说明**：

- 为什么要包一层自定义算子，而不在图里直接调 `flashinfer.comm.allreduce_fusion`：编译器要把这个调用当成一个不透明的节点，知道它改写了哪些张量（[`mutates_args`](#mut)），追踪时只推形状，不去执行真的跨卡通信。推形状本来要写一个 fake 实现，这里不用：所有结果都原地写回输入，没有返回值，也就没有新张量要推形状；
- 改写哪些张量，要和被替换的旧算子一致。旧的 `_C.fused_add_rms_norm(Tensor! input, Tensor! residual, ...)` 原地改两个参数，新算子在 `norm_out=None` 时也原地改 `allreduce_in` 和 `residual`：

| 旧：all-reduce 后调 `fused_add_rms_norm` | 新：`allreduce_fusion` 的参数 | 调用后里面是什么 |
|---|---|---|
| `input`（all-reduce 前的部分和） | `input=allreduce_in` | — |
| `residual` | `residual_in=residual` | — |
| `weight`、`epsilon` | `rms_gamma`、`rms_eps` | — |
| 调用后的 `input` | `norm_out=allreduce_in` | RMSNorm 的输出 |
| 调用后的 `residual` | `residual_out=residual` | 部分和之和加残差 |

Table: 旧算子与 FlashInfer 融合函数的参数对应（vLLM v0.35.0 的 `call_trtllm_fused_allreduce_norm`）

- 换一种做法会坏在哪：假如适配层让 FlashInfer 写进新分配的 `norm_out`，而 `replacement` 仍按原地语义把 `allreduce_in` 当结果返回，图里后面的节点读到的就是 all-reduce 前的部分和。用第二章的玩具数，GPU 0 会把 [1, 2] 当成 RMSNorm 的输出往下传，而不是 [1.398, 0.232]。这类错不报错，只在对拍时显形；
- 库的接口会变，适配层还要探测：导入时检查 `allreduce_fusion` 与 `create_allreduce_fusion_workspace` 两个函数都在，才把 `flashinfer_comm` 设成非空。2026-02-09 的 #33985 从旧的 `trtllm_allreduce_fusion` 换到这两个统一接口，改的就是这一层。

**③ 双实现对拍。** 新旧两条路径同时存在，正好拿旧的当参考。vLLM 的单元测试拿一个带 4 个 all-reduce 的小模型，不编译跑一遍（旧路径），用带 `AllReduceFusionPass` 的后端编译后再跑一遍（新路径），两份输出比较：

```python title="tests/compile/passes/distributed/test_fusion_all_reduce.py：两条路径对拍（vLLM v0.35.0，节选）"
compiled_model = torch.compile(model, backend=backend)
compiled_model(hidden_states)

results_unfused = model(hidden_states)
results_fused = compiled_model(hidden_states)
# !ref tol
torch.testing.assert_close(results_unfused, results_fused, atol=1e-2, rtol=1e-2)

# !ref count +3
assert all_reduce_fusion_pass.matched_count == 4, (
    f"{all_reduce_fusion_pass.matched_count=}"
)
backend.check_before_ops(model.ops_in_model_before(), fully_replaced=False)
backend.check_after_ops(model.ops_in_model_after())
```

**说明**：

- [容差](#tol)是每个元素 $$|a - e| \le 10^{-2} + 10^{-2} \cdot |e|$$。代入第二章玩具数的第一个输出 $$e = 1.3984375$$（bf16）：上限 $$0.01 + 0.01 \times 1.3984 = 0.02398$$，而 bf16 在 1 到 2 之间相邻两个数差 $$2^{-7} = 0.0078125$$，所以**差 3 格以内算通过，差 4 格失败**（PyTorch 2.2.2 CPU 上用 `assert_close` 实测：1.421875 通过，1.4296875 报错）。第二个输出 0.2324 处一格只有 $$2^{-10}$$，能容 12 格；
- 光比数值不够，还要[数替换了几处](#count)：模型里有 4 个 all-reduce，`matched_count` 必须是 4，并检查替换后的图里只剩 `flashinfer_trtllm_fused_allreduce_norm`。**换一种做法会坏在哪**：只比数值、不数替换，假如 pattern 因为某次重构一处也没匹配上，编译后的图和不编译完全一样，`assert_close` 必然通过，测试是绿的，新实现却一次也没被调用；
- 端到端测试 `tests/compile/fusions_e2e/test_tp2_ar_rms.py` 在两卡上跑真实模型的缩小版（4 层、随机权重），从日志里用正则 `allreduce_rms_fusion.py:\d+] Replaced (\d+) patterns` 取替换次数，Llama 3 8B 期望 `n_layers * 2 + 1`，32 层就是第二章第 1 节算的 65；
- 性能对拍用 #24248 加入的基准，两卡上比融合与不融合在贯穿例子形状上的时间：`torchrun --nproc_per_node=2 benchmarks/kernels/benchmark_fused_collective.py --num-tokens 64 8192 --hidden-dim 4096`。`FI_ALLREDUCE_FUSION_MAX_SIZE_MB` 那张上限表就是按这类基准调出来的。

**④ 切换开关。** 开关是 `PassConfig.fuse_allreduce_rms`，有三层：

```python title="vllm/config/vllm.py：-O2 下的默认值（vLLM v0.35.0，节选）"
def enable_allreduce_rms_fusion(cfg: "VllmConfig") -> bool:
    """Enable if TP > 1 and Hopper/Blackwell and flashinfer installed."""
    ...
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

节选省略了 ROCm 的分支。

**说明**：

- 字段的类型注解是 `bool`，默认值却是 `None`：`None` 表示「用户没说」，由优化级别 `-O2` 的表填成上面这个函数的结果；用户显式写了 `True` 或 `False` 就不动。第 3 节 DeepSeek V3 的止血代码靠的就是这个三态：`ar_rms_enabled is None and nvfp4` 才关，用户显式打开的只打警告。**换一种做法会坏在哪**：默认值写成 `False`，代码就分不清「用户关掉了」和「用户没设置」，按模型关默认值时会把用户显式的选择也一起覆盖掉；
- 用户的开关在命令行上：`vllm serve <模型> -cc.pass_config.fuse_allreduce_rms=False`，等价于 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`（vLLM v0.35.0 的 `docs/design/fusions.md`）。排查问题时，这一行就是在新旧实现之间切换的开关；
- 默认打开的范围改过几次：#34299 最初写的是 `has_device_capability(90)`（9.0 及以上都开）；四天后的 #34392 改成只认 9.0 和 10.0，加上 `data_parallel_size == 1`（注释指向 TP+DP 组合出错的 issue #34458），同一个提交按模型关掉了 DeepSeek V3 的 NVFP4；到 v0.35.0，10.0 放宽成 10.x 一族，DP 的条件已经不在这个函数里，又多了一条：开了 `VLLM_BATCH_INVARIANT` 就不融合，因为融合的结果和这一步的 batch 组成有关。

**⑤ 删除旧实现。** 这一步还没有发生，也不会因为这次迁移发生。原因在于旧的两个 kernel 不只是融合 all-reduce 的回退：

| 配置（vLLM v0.35.0） | all-reduce 走谁 | 加残差 + RMSNorm 走谁 |
|---|---|---|
| H100、TP=2、`-O2`（贯穿例子） | FlashInfer 融合 kernel | 同左，融在一起 |
| H100、TP=4，257 到 8192 个 token | 通信层按大小选：不到 8 MiB 是 custom all-reduce，再大是对称内存或 NCCL | 编译出的 RMSNorm |
| 不开编译（`-O0`、`--enforce-eager`） | 通信层按大小选：不超过 2 MiB 是 FlashInfer，到 8 MiB 是 custom all-reduce | `vllm_c` provider，调 `_C.fused_add_rms_norm` |
| TP=1 | 没有 all-reduce | 同上一行（开编译时由编译出的 RMSNorm 承担） |
| A100（capability 8.0） | `enable_allreduce_rms_fusion` 返回假，不融合 | 同上 |

Table: vLLM v0.35.0 里旧实现仍在承担的配置

**说明**：

- custom all-reduce 是 2 到 8 MiB 那一段的实现，也是 FlashInfer 用不了时的回退；`_C.fused_add_rms_norm` 是不开编译时的 RMSNorm 实现，**它们的主业不是回退**。迁移只拿走了它们在「两卡、开编译、Hopper / Blackwell」这一格里的工作；
- 对照 PagedAttention：它被删，是因为默认后端换掉之后，它在任何配置里都不再是主实现，最后 216 天只剩测试和基准调用。**一个旧实现能删的条件，是它只剩下「回退」这一个角色，并且这个回退也有了别的去处**；
- 所以这次迁移的终点不是删除，而是让旧 kernel 退回到它在别的格子里的主业。真要删，删的是适配层：哪天 vLLM 决定不再用 FlashInfer 的融合 kernel，要拆的是 `AllReduceFusionPass` 和 `flashinfer_all_reduce.py` 里为它建工作区的那部分。

### 6. 迁移中最常见的三类坑

新旧实现并存、跨两个仓库，出问题时现象在引擎里，原因可能在库里、在适配层里，也可能在版本上。三类最常见的坑，都用本文的真实事件说明：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：迁移后出问题时的定位顺序：先确认走的是哪条路径，再二分新旧实现、再查版本
flowchart TB
    S["<b>症状</b><br/>• 输出出现 NaN 或与参考不一致<br/>• 吞吐比预期低<br/>• 启动时报错或卡住"] --> Q1{"新实现真的被用上了吗"}
    Q1 -- "没有" --> R1["<b>回退在静默生效</b><br/>• 查 Replaced N patterns 与工作区日志<br/>• 查版本探测是否失败"]
    Q1 -- "用上了" --> Q2{"关掉新实现问题还在吗"}
    Q2 -- "消失" --> R2["<b>问题在新实现或适配层</b><br/>• 缩小到哪种形状、哪个模型<br/>• 对照库与适配层最近的提交"]
    Q2 -- "还在" --> R3["<b>问题在新实现之外</b><br/>• 与这次迁移无关，按普通回归查"]
    R2 --> Q3{"库的版本与引擎钉的一致吗"}
    Q3 -- "不一致" --> R4["<b>版本错配</b><br/>• 装回钉的版本再复现"]
    Q3 -- "一致" --> R5["<b>修适配层或按条件关默认值</b><br/>• 等库修好、升钉版本后再打开"]
```

**坑一：数值不一致。**

- **症状**：2026-05-20 vLLM 的 #43103「Bigger overlap for FI AR」把 `trigger_completion_at_end` 改成 `num_tokens > 16`，想让 16 个 token 以内的小 batch 更早放下一个 kernel 开跑。之后 batch=1、投机解码这类小形状上出现 NaN；
- **定位**：NaN 只在小 batch 出现，大 batch 正常，先指向和 token 数有关的分支；用上一节的开关 `-cc.pass_config.fuse_allreduce_rms=False` 关掉融合，NaN 消失，问题就在融合路径上。再对照最近改过的参数，落到这个开关：16 个 token 以内一定走 one-shot，而 one-shot 用的是 lamport 缓冲区；`trigger_completion_at_end` 为假时，kernel 在输出写完之前就发出 [PDL](# "tip: Programmatic Dependent Launch，Hopper 起的一种启动方式：后一个 kernel 可以在前一个 kernel 发出「可以开始了」的信号后就启动，不必等它整体结束。信号发得太早，后一个 kernel 就会读到没写完的数据。") 的「完成」信号，下一个 kernel 读到还没写好的 lamport 缓冲区（#45448 加的源码注释原话是「can read the uninitialized Lamport buffer and produce NaN」）；
- **修法**：2026-06-18 的 #45448「Complete one-shot fused all-reduce PDL at end to avoid NaN」把条件改成 `use_oneshot is True or num_tokens > 16`：one-shot 一律在结尾发信号，two-shot 本身有同步，保留提前发。从引入到修复 29 天，修复只动适配层一行参数，没有等 FlashInfer 发版。

  另一个例子是第 3 节的 DeepSeek V3 NVFP4：问题在库里，引擎这边只能按条件关默认值，等 FlashInfer 0.6.4 修好再打开。**同样是数值问题，出在适配层的引擎自己修，出在 kernel 里的只能关开关、等库发版**。

**坑二：版本错配。**

- **症状**：吞吐比预期低，或者开了多播的机器上录 CUDA Graph 时卡住，没有报错；
- **定位**：先看装的 FlashInfer 是不是引擎钉的那个：`pip show flashinfer-python` 对 `requirements/cuda.txt` 里的 `flashinfer-python==0.7.6.post1`。两种典型的错配：
  - 版本太旧，没有统一接口：导入时的 `hasattr` 探测失败，`flashinfer_comm` 是 `None`，pass 打一条 warning「Flashinfer is not installed or comm module not found, skipping allreduce fusion pass」后什么也不做，**不报错、不融合**，只表现为慢；
  - 版本旧到缺某个修复：`_resolve_fi_ar_backend` 单机默认选 `mnnvl`，v0.28.0 的源码注释写明这依赖 FlashInfer 0.6.12 及以后修好的一个 CUDA Graph 卡死问题（vLLM issue #35772）。手动装了更旧的 FlashInfer，默认后端就会踩回这个问题；
- **修法**：装回钉的版本；一时装不回，用 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm` 绕开 `mnnvl`，或者关掉融合。补丁也属于这一类：SGLang 那份 diff 只对 0.6.15 有效，`patch --dry-run` 让错配在构建镜像时就失败。

**坑三：回退失效或静默回退。**

- **症状**：一是新实现建不起来，引擎悄悄回到旧路径，只表现为慢；二是新实现出问题后想关掉止血，旧路径本身也不可用；
- **定位**：
  - 静默回退：工作区建不起来时，`get_fi_ar_workspace` 返回 `None`，pass 打一条 warning「Failed to initialize Flashinfer allreduce workspace. Flashinfer allreduce-norm fusion will be disabled.」后整体停用。没有 NVSwitch 多播时 `mnnvl` 先失败，日志里有「falling back to trtllm backend for single node」。拿 `VLLM_LOGGING_LEVEL=DEBUG` 启动，在日志里找 `Replaced N patterns`（每张卡、每个做了替换的编译区间各打一行），和期望的 `2 × 层数 + 1` 比，就知道新实现有没有被用上：两卡跑贯穿例子应当是两行 `Replaced 65 patterns`；
  - 旧路径不可用：v0.35.0 的 `docs/design/fusions.md` 写明 TP+DP、TP+PP 组合下这个融合目前是坏的（issue #34458、#35426）。这些组合下默认值仍会打开它，要靠用户显式关掉，所以先确认用户的并行配置在不在这个列表里；
- **修法**：静默回退的修法是让它不静默：上线前用端到端测试那样的方法数一遍替换次数。旧路径的可用性靠测试守着：第 ③ 步的单测每次都把不融合的路径当参考跑一遍，只要这个测试还在，回退路径就一直被执行，不会在没人走的时候悄悄坏掉。**回退路径要么被测试持续执行，要么就当它已经坏了**。

### 7. 小结

- 下沉看四条判据：复用面、接口稳定度、迭代速度、谁承担回归；上浮的理由是打补丁、钉提交、发版节奏和交付方式；
- 三种代价：双份维护、版本错配、跨仓库调试；
- 下沉之后的回归由库修 kernel、引擎关开关；能止血的前提是引擎留着回退路径；
- 一次迁移五步：判断何时迁、接口适配（自定义算子、参数与原地语义逐个对应、接口探测）、双实现对拍（数值容差加替换次数，再加基准）、三态开关、删除旧实现；旧实现只剩回退这一个角色时才能删；
- 三类坑：数值不一致（先关开关二分新旧路径，适配层的问题引擎自己修）、版本错配（对钉的版本，看探测和后端选择的日志）、静默回退（数 `Replaced N patterns`，用测试持续执行回退路径）。

## 八、本文小结

1. **一个融合算子经过三个仓库**：融合 all-reduce + RMSNorm 的源头是 TensorRT-LLM 的引擎内 kernel，2025-06-18 移植进 FlashInfer，SGLang 于 07-02、vLLM 于 07-11 接入；vLLM 在 2026-02-11 才在 `-O2` 下默认打开，前后 215 天。v0.35.0 里新旧实现按编译区间并存：两卡时上限折合 8192 个 token，正好等于默认的 `max_num_batched_tokens`，只有一个区间、全部融合；四卡时 256 个 token 以上回到分开的两步。FlashInfer 接过 kernel 的同时也接过了它的状态：每张卡约 512 MiB 的工作区。
2. **下沉分三步**：库里有了、引擎切过去并保留回退、引擎删掉自己的。PagedAttention 走完了三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；vLLM 的 custom all-reduce 被复制进 SGLang 与 FlashInfer，但没有引擎用库里的那份副本，这是复制，不是下沉；2026-08-20 起顶替它一半工作的，是工作区式的 `allreduce_fusion`。
3. **拿回有四种程度**：钉上游、维护分支、装好后打补丁、移植进引擎。vLLM v0.35.0 的 8 个外部项目里 7 个用自己组织下的仓库，1 个钉上游。
4. **FlashAttention 一直是分支，DeepGEMM 中途改成分支**：FlashAttention 分支装着 vLLM 专用的参数（`cp_world_size`、`s_aux`、`fa_version`）、自己的 CMake 构建和 stable ABI 绑定，一年改 35 次钉的提交。DeepGEMM 先钉上游 160 天，代价是按 Python 版本构建、ABI 白名单和兼容层；2026-09-15 因为上游正式版丢了两处移植，改成维护分支，绑定问题随后在分支里解决。SGLang 更早就维护了换成 TVM FFI 绑定的分支。
5. **跨引擎复用时 kernel 一份、接入代码两份**：vLLM 在编译 pass 里替换，SGLang 在模型层调用；能力探测、对库问题的绕行各写各的；钉的版本不同，同一个函数在 0.7.6.post1 里比 0.7.4 多一处修复和一种 FP8 模式。
6. **沉到框架时契约不变**：torchtitan 删掉自己的 Triton RMSNorm，接受约 1.1% 的吞吐差距改用 `nn.RMSNorm`，PyTorch v2.9.0 的 `_fused_rms_norm` 让它不改代码就拿到融合 kernel；`rms_norm` 对 channels-last、复数、数据类型不一致的输入退回原语组合。
7. **判据与代价**：下沉看复用面、接口稳定度、迭代速度、谁承担回归；任何方向的挪动都带来双份维护、版本错配、跨仓库调试。下沉后的回归由库修 kernel、引擎关开关，引擎留着的回退路径就是止血的那条路。
8. **迁移的五步与三类坑**：判断何时迁、接口适配、双实现对拍（容差 `atol=rtol=1e-2` 加替换次数 65）、三态开关、删除旧实现；vLLM 的 custom all-reduce 与 `_C.fused_add_rms_norm` 还是别的配置的主实现，所以不删。出了问题先关开关二分新旧路径，再查版本、数替换次数：#43103 引入、#45448 修掉的小 batch NaN 出在适配层的一个参数上，29 天修好，没有等库发版。

## 九、自测

1. 按「下沉三步」，融合 all-reduce + RMSNorm、CUDA PagedAttention、vLLM 的 custom all-reduce 在 vLLM v0.35.0 里各走到了哪一步？

   <details markdown="1"><summary>答案</summary>
   融合 all-reduce + RMSNorm 走到第二步：FlashInfer 有（2025-06-18），vLLM 在 `-O2`、TP > 1、H100 上默认用它（2026-02-11 起），但分开的 all-reduce 和 `_C.fused_add_rms_norm` 还在，承担不开编译、TP=1、超过上限的情况。PagedAttention 走完了三步：2024-05-08 改用 FlashAttention 分支，2026-07-02 删除 CUDA 版本（ROCm 的一份因为没有替代还在）。custom all-reduce 走到第二步的一半：FlashInfer 里那份改编自 v0.8.2 的副本没有引擎用，但 v0.29.0 起 vLLM 对不超过 2 MiB 的单独 all-reduce 默认先用 FlashInfer 的 `allreduce_fusion`，更大的消息仍走自己的，所以没有删。
   </details>

2. vLLM 2025-07-11 第一版的融合算子里，消息超过上限时走什么？v0.35.0 里这个回退换到了哪里？

   <details markdown="1"><summary>答案</summary>
   第一版在算子内部判断：超过 `_FI_MAX_SIZES`（TP=2 时 1 MiB）就调 vLLM 自己的 all-reduce，再调 `torch.ops._C.fused_add_rms_norm`。v0.35.0 里回退换到编译区间：`AllReduceFusionPass.is_applicable_for_range` 只在区间上界不超过 `max_token_num` 时替换，超过的区间图里保留 all-reduce 和 RMSNorm 两步，all-reduce 由通信层按大小选实现。但贯穿例子（H100、两卡、`vllm serve` 默认）里上限 64 MiB 折合 8192 个 token，正好等于 `max_num_batched_tokens`，`_set_compile_ranges` 不加切点，只有 `Range(1, 8192)` 一个区间，全部融合；四卡时上限 2 MiB 折合 256 个 token，才会切出不融合的 `Range(257, 8192)`。
   </details>

3. vLLM 对 DeepGEMM 钉上游的 160 天里，付出了哪三样代价？后来为什么改成维护分支？

   <details markdown="1"><summary>答案</summary>
   代价：一是 pybind11 绑定链接 CPython 私有符号，要为每个 Python 版本各编一份 `.so`（2026-05-01 试过改成一份，第二天回滚）；二是它不在 stable ABI 上，`check-torch-abi.py` 的白名单只能放行 `third_party/deep_gemm/_C*.so`；三是上游 Python 接口会变，`vllm/utils/deep_gemm.py` 要维护兼容层，用 `getattr` 逐个探测函数。改成分支的直接原因不是这三样，而是上游 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植：留在 `nv_dev` 就升不了级，升到正式版就丢功能。分支在正式版上补五个提交，两边都要到了；前两样代价随后也在分支里消掉，兼容层还在。
   </details>

4. SGLang 在 Kimi K3 镜像里给 FlashInfer 打的补丁属于哪一种「拿回」？它活了多久，为什么能删？

   <details markdown="1"><summary>答案</summary>
   属于「装好后打补丁」：不 fork，在 Dockerfile 里把一份 5639 行的 diff 用 `patch` 打进已安装的 FlashInfer 0.6.15。2026-07-29 加入，08-12 随「Bump FlashInfer to 0.6.17 and remove Kimi K3 workarounds」删除，活了 14 天。能删应是因为 0.6.17 已包含需要的改动（按升级与删除同在一个提交推断）；这份 diff 只对 0.6.15 有效，所以补丁在的时候 FlashInfer 的版本被钉死。
   </details>

5. FlashInfer 0.7.6.post1 发布于 12-03，#9949 在 11-26 就进了 main，0.7.6.post1 里有没有它？怎么查？

   <details markdown="1"><summary>答案</summary>
   没有。0.7.6 的发布分支在 11-20 从 main 分出，之后只挑了一部分提交过去，#9949 不在其中。发版日期晚于提交日期，说明不了包含关系。在 FlashInfer 的完整克隆里跑 `git merge-base --is-ancestor e4e029deb v0.7.6.post1`，退出码 1 表示不含；挑选过去的提交哈希会变，还要在 `git log v0.7.6.post1` 里按 PR 号搜一遍。
   </details>

6. torchtitan 在 2025-03-19 改用 `nn.RMSNorm` 时，提交说明记录的吞吐变化是多少？这个差距后来怎样补回来？

   <details markdown="1"><summary>答案</summary>
   Llama 8B 上每秒 token 数从 5233 降到 5173，约 1.1%。当时的 `nn.RMSNorm` 是原语组合；2025-07-18 PyTorch 合入 CUDA 融合 kernel `_fused_rms_norm`（v2.9.0），`rms_norm` 在输入不是 channels-last、不是复数、权重与输入数据类型一致时转给它。torchtitan 不用改代码就拿到了融合 kernel。
   </details>

7. 2026-02-15 vLLM 发现融合 all-reduce 在 DeepSeek V3 NVFP4 上出错。引擎这一侧怎样止血，又怎样恢复？止血依赖什么前提？

   <details markdown="1"><summary>答案</summary>
   止血：`DeepseekV3ForCausalLM.verify_and_update_config` 在模型是 NVFP4 量化、用户没有显式设置时把 `fuse_allreduce_rms` 设成 False，用户显式打开则只打警告。恢复：02-20 把 `flashinfer-python` 从 0.6.3 升到 0.6.4，删掉这段代码，重新默认打开。前提是 vLLM 一直保留着不融合的路径：关掉 pass，图里回到 all-reduce 加 RMSNorm 两步，仍能运行。
   </details>

8. 把 vLLM 的单元测试里那行 `assert all_reduce_fusion_pass.matched_count == 4` 删掉，只留 `assert_close(..., atol=1e-2, rtol=1e-2)`，会漏掉什么样的错误？第二章玩具数的第一个输出是 bf16 的 1.3984375，融合路径的结果要差几格 bf16 才会让 `assert_close` 失败？

   <details markdown="1"><summary>答案</summary>
   会漏掉「新实现根本没被用上」：如果 pattern 因为重构一处也匹配不上，编译后的图和不编译一样，两边输出逐位相同，`assert_close` 必然通过，测试是绿的，FlashInfer 的 kernel 却一次也没被调用。所以要同时数替换次数（单测 4 处，端到端 Llama 3 8B 是 `2 × 层数 + 1`，32 层 65 处）。容差上限是 $$0.01 + 0.01 \times 1.3984 = 0.02398$$，bf16 在 1 到 2 之间一格是 $$2^{-7} = 0.0078125$$，差 3 格（1.421875）通过，差 4 格（1.4296875）失败。
   </details>

9. 一位用户在两卡 H100 上用 vLLM v0.35.0、手动装的旧版 FlashInfer 跑 Llama 3 8B，吞吐比同事的机器低，日志没有报错。按本文的定位顺序，先查什么、看哪几行日志、怎么修？

   <details markdown="1"><summary>答案</summary>
   先确认新实现有没有被用上：用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，找 `Replaced N patterns`，和 65 比；再看有没有 warning「Flashinfer is not installed or comm module not found, skipping allreduce fusion pass」（旧版 FlashInfer 没有 `allreduce_fusion` / `create_allreduce_fusion_workspace`，导入探测失败，pass 静默停用），以及工作区的「Initialized FlashInfer Allreduce norm fusion workspace with backend=…」或「Failed to initialize …」。然后 `pip show flashinfer-python`，对 vLLM `requirements/cuda.txt` 钉的 `0.7.6.post1`。修法是装回钉的版本；装不回又在默认的 `mnnvl` 后端上遇到录图卡住，可以设 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`，或用 `-cc.pass_config.fuse_allreduce_rms=False` 关掉融合。
   </details>

[《系列总结与通关自测》中的 RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-consumers)把这个迁移缩到两个消费方：分别接入，共用一套契约测试，在支持矩阵里签字，再按同一份记录切默认或回滚。

[^q0]: 下沉的条件有四条：复用面大（不止一个引擎要它，如融合 all-reduce + RMSNorm 被 TensorRT-LLM、SGLang、vLLM 使用）；接口能不带引擎私有状态（PagedAttention 的读路径用块表作显式参数，融合 all-reduce 只在创建工作区时传一次进程组）；引擎不再需要频繁改它；库团队能承担 kernel 的回归，引擎保留开关与回退。下沉分三步：库里有了、引擎切过去并保留回退、引擎删掉自己的，到第三步维护负担才真正转移，PagedAttention 从库支持块表到 2026-07-02 删除隔了两年多。引擎把外部实现拿回来的理由是：要上游没有的改动（vLLM FlashAttention 分支的 `cp_world_size`、`s_aux`）、要上游正式版里没有的移植（DeepGEMM）、要按自己的节奏改和回滚、要统一交付方式（stable ABI、包名）；拿回的程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎。详见[第三章](#三下沉引擎的算子进入领域库)、[第四章](#四上浮引擎把外部实现拿回来维护)、[第七章](#七下沉与上浮的判据和代价)。

[^q1]: FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（DCP 用的 `cp_world_size` 等、attention sink 的 `s_aux`、选 FA2 / FA3 / FA4 的 `fa_version`）、自己的 CMake 构建与安装到 `vllm/vllm_flash_attn` 的包名、PyTorch stable ABI 绑定；v0.35.0 之前一年改了 35 次钉的提交，其中 3 次回滚，分支让它按自己的节奏发版和回滚，代价是与上游同步（最近一次压缩同步 +33942 / −7102 行，分支独有 106 个非合并提交）。DeepGEMM 一开始 vLLM 不改 kernel，钉上游 `nv_dev` 分支上的提交就够，代价是按 Python 版本各构建一份、留在 ABI 白名单上、维护兼容层，这些都忍得住；到 2026-09 上游的 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植，留在原处升不了级、升上去丢功能，vLLM 才在 09-15 改钉自己的分支（正式版加五个提交），10-06 又在分支里把绑定换成一份 abi3。SGLang 更早就维护了换成 TVM FFI 绑定的 `sgl-project/DeepGEMM`。详见[第四章](#四上浮引擎把外部实现拿回来维护)。

[^q2]: 它最早是 NVIDIA 推理引擎 TensorRT-LLM 的内部 kernel；2025-06-18 FlashInfer 合入 #1131 把它移植进来，06-30 随 v0.2.7 发布，07-14 去掉只能在 SM100 上构建的限制。SGLang 于 2025-07-02 在模型层接入，vLLM 于 07-11 以编译 pass 接入，第一版在算子内部按消息大小判断，超过 1 MiB 退回自己的 all-reduce 加 `_C.fused_add_rms_norm`。之后 vLLM 在 2025-11-10 按 compute capability 分表给出上限（H100、TP=2 为 64 MiB），2026-02-09 改用 FlashInfer v0.6.0 的统一接口 `allreduce_fusion`，02-11 在 `-O2`、TP > 1、装了 FlashInfer 时默认打开，从接入到默认用了 215 天。v0.35.0 钉 `flashinfer-python==0.7.6.post1`，回退改由编译区间承担。详见[第二章](#二融合-all-reduce--rmsnorm-从引擎走进-flashinfer)。

[^q3]: 到引擎删掉自己那一份的时候。下沉分三步：领域库实现并发布同一个契约；引擎接入库的实现，自己的留作回退，基准站住后默认打开；回退路径长期没人走了，引擎删掉自己的 kernel、测试和基准。只走到第一步是复制：vLLM 的 custom all-reduce 被改编进 SGLang 和 FlashInfer，但两个引擎都不用 FlashInfer 那一份，维护负担反而多了；后来 vLLM 用工作区式的 `allreduce_fusion` 顶替它对小消息的那一半，这才是第二步。PagedAttention 走完了三步，2026-07-02 删除 1472 行；ROCm 的一份因为没有替代还在，第三步要等每个平台都有替代。详见[第三章](#三下沉引擎的算子进入领域库)。

[^q4]: kernel 是同一个 `flashinfer.comm.allreduce_fusion`，但两边不同：vLLM 在编译 pass 里替换图，SGLang 在模型层直接调用；vLLM 用 `hasattr` 探测接口，SGLang 还用 `inspect.signature` 看三个可选参数；vLLM 为 flashinfer#1223 在小 batch 时强制 `trigger_completion_at_end`，SGLang 用 `_FixedTorchDistBackend` 修正 FlashInfer 广播时把组内 rank 当全局 rank 的问题。版本上，vLLM 钉的 0.7.6.post1 在相关文件上比 SGLang 钉的 0.7.4 多两个提交：缓冲区清零大小的修复（#9379）和 MNNVL 后端的分组 FP8 模式（#3850）。两个引擎装不进同一个环境，各自等待、各自升级，2026 年里两边升 FlashInfer 都发生过回滚。详见[第五章](#五跨引擎复用同一个库两种钉法)。

[^q5]: 先切过去，等框架的实现站住后删掉自己的，契约由框架的公开接口承担。torchtitan 在 2025-02-06 删掉自己的 Triton `fused_rmsnorm`（369 行），03-19 改用 `nn.RMSNorm`，提交说明记录 Llama 8B 吞吐从每秒 5233 降到 5173 个 token（约 1.1%），04-17 删掉 `norm.py` 与 `norm_type` 配置；2025-07-18 PyTorch 合入 `_fused_rms_norm`（v2.9.0），`rms_norm` 的签名不变，对 channels-last、复数、权重与输入数据类型不同的输入退回原语组合，torchtitan 不改代码就拿到融合 kernel。PyTorch 自己对 FlashAttention 也从复制进 ATen（2022-09-09）改成钉上游的子模块（2025-02-26，删除 5749 行）。详见[第六章](#六下沉到框架pytorch-吸收的算子)。

[^q6]: 由两边分担：库团队修 kernel 并发版，引擎团队负责发现、按条件关掉默认值、改钉版本、再打开。vLLM 在 2026-02-11 默认打开融合 all-reduce，02-15 发现它在 DeepSeek V3 NVFP4 上出错，在 `DeepseekV3ForCausalLM.verify_and_update_config` 里对用户未显式设置的情况关掉默认、对显式打开的只打警告；02-20 升 `flashinfer-python` 0.6.3 → 0.6.4 后删掉这段代码、重新打开。能这样止血，前提是引擎留着不融合的路径；这也是下沉之后迟迟不删引擎自己实现的一个理由。详见[第七章第 3 节](#3-三种代价)。
