---
layout: post
series: operator-engineering
title: "算子工程（06）：算子在库之间的流动"
subtitle: "Operators Flowing Between Libraries: Sinking into Shared Libraries, Taking Them Back, and Reuse Across Engines"
tags: [Operator, Kernel, vLLM, SGLang, FlashInfer, DeepGEMM, PyTorch, Architecture, AI-Infra]
catalog: true
date: 2026-09-07
---

> **更新 @2027-01-02**：本文的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布），SGLang 是 v1.0.1（2026-12-22 发布），FlashInfer 是 vLLM 钉的 0.7.6.post1 与 SGLang 钉的 0.7.7，torchtitan 是 v0.5.0，各库的提交经过也写到这一天。讲某次提交时引用的是那次提交的代码。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)回答了「一个算子现在在哪一层」，[《算子的放置判据》](/operator-placement-criteria.html)回答了「它应该在哪一层」。两篇看的都是 vLLM v0.35.0 这一个时间点。这一篇回答「怎样搬」，把时间轴拉开：同一个算子，过去在哪个库，后来搬到了哪个库，搬的时候两边各改了什么。

例子贯穿全篇，还是那两块 H100：vLLM v0.35.0 以 [TP](# "tip: Tensor Parallelism，张量并行：把一层的权重切到多块卡上。按行切分的线性层算完要做一次 all-reduce，把各卡的部分和加起来。")=2 服务 Llama 3 8B（bf16，默认配置）。每层 o_proj 和 down_proj 之后各有一次 all-reduce，后面紧跟加残差和 [RMSNorm](# "tip: Root Mean Square Layer Normalization，均方根归一化：x / sqrt(mean(x²) + eps) × weight。")。谁来做这三步，一年多里换过人：

- 以前，vLLM 用自己写的两个 kernel：custom all-reduce，加上 `fused_add_rms_norm`；
- 现在（v0.35.0 默认配置），用 FlashInfer 的一个融合 kernel `allreduce_fusion`，一次做完。

而这个融合 kernel 也不是 FlashInfer 写的，它最早写在 NVIDIA 的推理引擎 [TensorRT-LLM](# "tip: NVIDIA 开源的推理引擎（TRT-LLM），自带一整套通信与融合 kernel。") 里，经过三个仓库才到 vLLM。本文的核心问题是：

> **一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？[^q0] vLLM 对 FlashAttention 一直维护自己的分支，对 DeepGEMM 先钉上游、五个月后也改成了分支，为什么？[^q1]**

## 一、总览

本文按**算子流动的方向**来组织。第二章先把贯穿例子的经过按真实提交日期排出来，后面几章都拿它当样本；第三章讲往下沉（引擎 → 领域库），第四章讲往回拿（领域库 → 引擎的分支或补丁），第五章讲同一个库同时被两个引擎依赖时的样子，第六章讲沉到框架里（引擎 → PyTorch）；第七章把前面的案例归成判据和代价。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：从一个融合算子的经过，到下沉、上浮、复用的判据
flowchart TB
    C2["<b>贯穿例子的经过（第二章）</b><br/>• 融合 all-reduce + RMSNorm 经过三个仓库<br/>• 从接入到默认打开用了 215 天<br/>• 新旧实现按消息大小分工"]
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
    C7["<b>判据、代价与迁移步骤（第七章）</b><br/>• 时机：复用面变大、接口稳定下来就下沉，改得更勤就拿回<br/>• 双份维护、版本错配、跨仓库调试<br/>• 迁移五步：判断、适配、对拍、开关、删除<br/>• 三类坑：数值不一致、版本错配、静默回退"]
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
| 二 | 贯穿例子的经过 | 起点：两个 kernel 与 65 次多余的显存往返<br/>进入 FlashInfer：工作区与两个后端<br/>两个引擎接入：迁移前后的调用链<br/>从可选到默认的 215 天<br/>H100 上接到多大：编译区间 |
| 三 | 下沉 | 下沉分三步<br/>PagedAttention 走完了三步<br/>custom all-reduce：复制，再被另一个 kernel 顶替<br/>两个 all-reduce 为什么一个沉得下去、一个沉不下去 |
| 四 | 上浮 | 四种拿回的程度<br/>FlashAttention 分支里多了什么<br/>DeepGEMM：先钉上游，再改成分支<br/>临时拿回：补丁与移植 |
| 五 | 跨引擎复用 | 两个引擎的依赖与钉版本<br/>同一个 kernel，两份接入代码<br/>钉不同版本的后果<br/>按 kernel 分发 |
| 六 | 下沉到框架 | torchtitan 的 RMSNorm<br/>框架吸收算子时契约不变<br/>PyTorch 吸收的其他算子 |
| 七 | 判据和代价 | 什么时候该挪：四件事随时间怎样变<br/>上浮的理由<br/>三种代价<br/>判定流程<br/>一次迁移的完整步骤<br/>迁移后的三类坑 |
| 八 | 本文小结 |  |
| 九 | 自测 | 10 道题 |
| 十 | 附录 | 两个引擎的接入对照 |

Table: 本文的章节安排

## 二、融合 all-reduce + RMSNorm 从引擎走进 FlashInfer

> **融合的 all-reduce + RMSNorm 是怎样从一个引擎的内部 kernel，变成 vLLM 在 H100 上默认走的路径的？[^q2]**

### 1. 起点：两个 kernel

#### 不融合时分两步算

TP=2 时，o_proj 按行切在两张卡上，每张卡算出的只是部分和，要先做一次 **all-reduce**：两张卡的部分和逐元素相加，结果同时留在两张卡上。接着加残差、做 RMSNorm。不融合的话，这是两个 kernel：

1. **all-reduce**：vLLM 自己的 custom all-reduce（`csrc/custom_all_reduce.cuh`）。它不经过 [NCCL](# "tip: NVIDIA Collective Communications Library，NVIDIA 的通用集合通信库，all-reduce、all-gather 等都有，按消息大小和拓扑自动选算法。")，而是让每张卡直接读对端显存里的部分和、自己相加，对小消息延迟更低；消息不小于它的上限 8 MiB（`CustomAllreduce` 的 `max_size=8192 * 1024`）时交给别的实现；
2. **加残差 + RMSNorm**：vLLM 自己的 `_C.fused_add_rms_norm`，schema 是 `fused_add_rms_norm(Tensor! input, Tensor! residual, ...)`：两个参数都带 `!`，原地改写。kernel 先算 `residual ← input + residual`，再把 `RMSNorm(residual)` 写回 `input`。

#### 用两个数走一遍

取一组能手算的数（hidden 取 2，与[《推理侧算子》](/inference-side-operators.html)用的是同一组）：GPU 0 的部分和是 [1, 2]，GPU 1 的是 [10, −1]，残差 [1, 1]，RMSNorm 的权重 [1, 1]。

![all-reduce、加残差、RMSNorm 融合前后 GPU 0 上的缓冲区（示例数值）](/img/in-post/inference-side-operators-ar-fusion.svg)

**说明**：

- all-reduce 得 [11, 1]，加残差得 [12, 2]，均方根 $$\sqrt{(144 + 4) / 2} = 8.602$$，输出 [1.395, 0.233]（PyTorch 2.2.2 CPU，fp32；存成 bf16 是 [1.3984375, 0.232421875]）；
- 拆开时，all-reduce 的结果 [11, 1] 要写回显存，下一个 kernel 再读进来；融合后这个中间张量不存在，两次 kernel 启动也变成一次。

#### 真实形状下多出多少读写

消息是 `[T, 4096]` 的 bf16，每个 token 8 KiB。o_proj、down_proj 每层各一次 all-reduce，嵌入层 `VocabParallelEmbedding` 在 TP > 1 时也有一次，一步 1 + 32 × 2 = 65 次，每一次后面都紧跟一个 RMSNorm（嵌入层之后是第 0 层不带残差的那次）：

| 一步 | 一次的消息 | 拆开时多出的写 + 读，65 次合计 | 按 H100 的 3.35 TB/s 折算 | 多出的 kernel 启动 |
|---|---:|---:|---:|---:|
| decode，64 个请求 | 64 × 8 KiB = 512 KiB | 2 × 512 KiB × 65 = 65 MiB | 约 20 µs | 65 |
| prefill，8192 个 token | 8192 × 8 KiB = 64 MiB | 2 × 64 MiB × 65 = 8.1 GiB | 约 2.6 ms | 65 |

Table: 不融合 all-reduce 与 RMSNorm 时每一步多出的显存往返（Llama 3 8B，TP=2，估算）

**说明**：

- decode 一次只有 512 KiB，读写本身很快，省下的主要是 65 次 kernel 启动；prefill 省下的主要是 8.1 GiB 的显存往返。vLLM v0.35.0 的文档 `docs/design/fusions.md` 给这项融合标的收益是 5–20%；
- 表里只算了中间张量的那一次写和读，是纯带宽的估算，不是实测。

#### 融合 kernel 最早写在 TensorRT-LLM 里

这样的融合 kernel，NVIDIA 先在自己的推理引擎 TensorRT-LLM 里写了：`cpp/tensorrt_llm/kernels/communicationKernels/` 下的 all-reduce 融合 kernel，只服务 TensorRT-LLM。**一个算子开始流动，起点常常是某个引擎为自己写的内部实现**：它先证明融合有收益，别人再来搬。

### 2. 进入 FlashInfer

#### 从内部实现变成公开函数

FlashInfer 在 2025-06-18 把它搬了过来（#1131），提交说明只有一句：「Add all reduce fusion kernels from trt-llm.」来源在名字里还看得到：FlashInfer 0.7.6.post1 的 `flashinfer/comm/trtllm_ar.py`，函数名都带 `trtllm_` 前缀。

这一步把 kernel 从「一个引擎的内部实现」变成了「领域库的公开函数」：

- 契约变成了 Python 函数签名：输入、残差、RMSNorm 的权重和 eps、一个预先创建的工作区，加一个 `pattern` 选择融合到哪一步（只做 all-reduce、加残差 + RMSNorm、再加 FP8 / [NVFP4](# "tip: NVIDIA 在 Blackwell 上引入的 4 bit 浮点格式，每 16 个元素共用一个 FP8 的 scale。") 量化等）；
- 交付变成了 FlashInfer 的 wheel 加 JIT 编译：v0.2.7（2025-06-30）是第一个带它的版本；
- 硬件范围由 FlashInfer 自己扩：最初只能在 compute capability 10.0（Blackwell，SM100）上构建，2025-07-14 的提交「Remove sm100+ requirement for trtllm allreduce kernels (#1249)」给 FP4 量化用到的 SM100 专有指令补了软件实现，从此 H100（SM90）也能用。

#### 工作区：两张卡都能读写的一块显存

契约里那个「预先创建的工作区」是什么？融合 kernel 不经过 NCCL，两张卡直接往对方的显存里写。这就需要一块**双方都能读写**的显存，而且要在第一次调用前分配好、互相告诉对方地址。这块显存就是工作区。

#### 怎样知道对方写完了

办法是先把格子全填成一个不会出现的「空」值，看到不是空了，就是写好了。这叫 [lamport](# "tip: Lamport 式同步：省掉单独的「写完了」标志位，靠数据本身不再是空值来判断。名字来自 Leslie Lamport。") 同步：

![靠「空」值判断对端写完没有：接收缓冲区的四个时刻](/img/in-post/operators-flowing-between-libraries-lamport.svg)

**说明**：好处是边到边加，不用等对方全部写完再发一个「写完了」的信号，小消息延迟低；代价是用完必须清回「空」。清理要花时间，所以备三份轮着用：这一轮用一份，同时清另一份。

#### 工作区有多大：`trtllm` 后端

在 TensorRT-LLM 里，工作区由引擎自己的通信层管理；搬进 FlashInfer 之后，变成用 `create_allreduce_fusion_workspace` 创建、调用时当参数传进去。FlashInfer 有几种后端，从 TensorRT-LLM 搬来的这一种叫 `trtllm`。贯穿例子里（两卡，按 8192 个 token 创建）它的工作区长这样：

![FlashInfer trtllm 后端的 all-reduce 融合工作区（TP=2，max_token_num 8192，hidden 4096，bf16）](/img/in-post/operators-flowing-between-libraries-workspace.svg)

**说明**：

- **每张卡约 512 MiB，大小跟 token 上限成正比**，这是接入融合 kernel 的显存代价。一份缓冲区是 2 张卡 × 8192 个 token × 4096 维 × 2 字节 = 128 MiB；lamport 缓冲区有三份，384 MiB；再加一份普通缓冲区 128 MiB；标志位只有 2 KiB；
- `workspace_tensor` 是传给 kernel 的唯一参数：7 个 int64 地址，下标 1、3、5 指向对端那张卡。kernel 不需要知道进程组，**进程组只在创建工作区、交换地址时用一次**，第三章第 4 节会用到这一点。

#### vLLM 先试的是 `mnnvl` 后端

FlashInfer 后来又写了一种后端 `mnnvl`：一张卡往多播地址写一次，由 [NVSwitch](# "tip: 机箱里把所有 GPU 的 NVLink 接到一起的交换芯片。它支持多播：一次写入同时送到组里的每一张卡。") 同时送到所有卡。两种后端的契约相同，都从 `allreduce_fusion` 进，差别在里面：

| | `mnnvl` | `trtllm` |
|---|---|---|
| 数据怎样送到对端 | 写一次多播地址，NVSwitch 复制到每张卡 | 逐个写每张对端卡的缓冲区 |
| 什么机器能用 | 有 NVSwitch 多播；跨机时 vLLM 还要求 Blackwell | 单机，卡之间能直接读写 |
| 贯穿例子要的工作区 | 三份 128 MiB 的多播缓冲区，共 384 MiB | 三份 128 MiB 加一份普通缓冲区，共 512 MiB |
| 累加精度 | 总是 fp32 | 由参数 `fp32_acc` 决定 |

Table: FlashInfer 融合 all-reduce 的两种后端（0.7.6.post1；工作区按 TP=2、8192 个 token、hidden 4096、bf16 计算，没有计分配时的对齐）

vLLM v0.35.0 单机上默认先试 `mnnvl`，源码注释给的理由是 H200、B200 的 TP=4 和 TP=8 上吞吐高约 3–5%；多播建不起来，就打一条 warning 退回 `trtllm`。要固定用哪一种，设 `VLLM_FLASHINFER_ALLREDUCE_BACKEND`。

### 3. 两个引擎接入

FlashInfer 发版两天后就有引擎接入，两家的接法不同：

- **SGLang**（2025-07-02，#7621）：在模型代码的 RMSNorm 里直接调用；
- **vLLM**（2025-07-11，#20691）：不动模型代码，编译时在计算图里找「all-reduce 后面紧跟 RMSNorm」，换成一个调用 FlashInfer 的自定义算子。

#### vLLM 第一版：在算子内部判断大小

vLLM 第一版的自定义算子是这样的：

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

#### 编译时怎样找到并换掉

vLLM 默认用 `torch.compile` 把模型的前向抓成一张 [FX 图](# "tip: torch.fx 的计算图：每个节点是一次算子调用（如 torch.ops.vllm.all_reduce），边是张量的数据依赖。编译器在这张图上做改写，再交给 Inductor 生成代码。")，在生成代码之前先跑一串改写程序，每一个叫一个 **pass**。`AllReduceFusionPass` 就是其中一个，它像文本编辑器的「查找替换」，只不过查的是图，用的是 Inductor 的 [pattern matcher](# "tip: torch._inductor.pattern_matcher：先用一个普通的 Python 函数写出「要找的子图」（pattern），再写一个「换成什么」（replacement），它在 FX 图里找到所有匹配处并替换。")：

- 查找：all-reduce 后面接 `fused_add_rms_norm`；
- 替换成：调一次融合算子。

模型代码一行不改，换不换只在编译时决定。pass 改图前后各有哪些节点，见[《通信算子》](/communication-operators-all-reduce-and-overlap.html#34-图上换掉的是哪几个节点)。

#### 迁移前后的调用链

迁移前后，o_proj 之后这一步的调用链：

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

- 左边两个 kernel 都在 vLLM 自己的 `.so` 里（`_C_custom_ar`、`_C`）；右边真正干活的 kernel 在 FlashInfer 的包里，vLLM 只剩一层薄的接入代码（两个引擎的对照在第五章第 2 节）；
- 左边的调用链没有消失：不开编译、TP=1、超过上限的那段 batch，仍是分开的两步。只是 v0.29.0 起，两步里的 all-reduce 也先问 FlashInfer（H100 两卡接 64 MiB 以内、四卡接 2 MiB 以内，第三章第 3 节）。**迁移之后有一段时间，同一个计算在一个进程里有两条路径**，本章第 5 节画出它们并存时的样子；
- SGLang 的接入点不同：它在 RMSNorm 的 `forward` 里直接调 `flashinfer_allreduce_residual_rmsnorm`，这个函数每次都检查 FlashInfer 是否可用、卡数、工作区是否建好，任何一条不满足就返回 `(None, None)`，调用方再走不融合的路。**vLLM 在编译时按 token 数区间决定换不换，SGLang 在每次调用时决定**。

### 4. 从可选到默认：215 天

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
| 10 | 2026-12-03 ～ 12-10 | FlashInfer | — | 发布 0.7.6.post1（12-03）和 0.7.7（12-10） |
| 11 | 2026-12-07 | vLLM | v0.35.0 | 钉 FlashInfer 0.7.6.post1 |
| 12 | 2026-12-19 | SGLang | v1.0.1 | 钉 FlashInfer 0.7.7；融合 all-reduce 只在 Blackwell 上自动打开，H100、H200 要用参数打开 |

Table: 融合 all-reduce + RMSNorm 在三个仓库里的十二个时间点（提交日期）

![融合 all-reduce + RMSNorm 在 FlashInfer、SGLang、vLLM 之间的时间线](/img/in-post/operators-flowing-between-libraries-ar-norm-timeline.svg)

**说明**：

- 圆圈里的编号对应上表；vLLM 一行的底色是那段时间里默认配置走的实现：2026-02-11 之前是 vLLM 自己的两个 kernel，之后在 `-O2`、TP > 1、H100 上是 FlashInfer；
- **从 vLLM 接入到默认打开用了 215 天**（2025-07-11 到 2026-02-11），从 FlashInfer 移植算起是 238 天。这段时间里上限从 1 MiB 调到 64 MiB，接口换过一次，还新增了专门的基准脚本：默认打开，要等性能和正确性都在 vLLM 自己的基准上站住；
- 两个引擎各自接入、各自调上限、各自换接口：SGLang 在模型层调用，vLLM 在编译 pass 里替换。kernel 是同一个，接入代码是两份（第五章）。

### 5. H100 上接到多大：三条路径按大小分工

#### 上限折成 token 数

融合 kernel 不是多大的消息都接。vLLM 按 GPU 和卡数写了一张上限表 `FI_ALLREDUCE_FUSION_MAX_SIZE_MB`，超过的交回原来的两步。一个 token 的隐藏状态是 4096 × 2 字节 = 8 KiB，折成 token 数：

| TP | FlashInfer 融合 | 折合 token 数 | 超过之后：vLLM 的 custom all-reduce | 再往上：PyTorch 对称内存，最后是 NCCL |
|---:|---|---:|---|---|
| 2 | 不超过 64 MiB | 8192 | 轮不到：它自己只接 8 MiB 以下 | 超过 64 MiB |
| 4 | 不超过 2 MiB | 256 | 2 到 8 MiB | 8 MiB 起 |
| 8 | 不超过 0.5 MiB | 64 | 轮不到：八卡时它只接 256 KiB 以内 | 超过 0.5 MiB |

Table: H100 上三条路径各接多大的消息（vLLM v0.35.0 默认配置，Llama 3 8B，bf16）

后两列换的只是 all-reduce，RMSNorm 由编译生成的 kernel 单独做。每种实现怎样逐个判断接不接，见[《通信算子》](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选)。

**卡越多，融合的上限越低**：batch 128 的 decode 在 TP=2、TP=4 上都融合，在 TP=8 上超过 64 个 token，不融合。

#### 上限变成编译区间的切点

第一版在算子内部判断「超过上限就退回」，现在的 vLLM 换了做法：**编译时就定好**。vLLM 按 token 数把编译切成几个**区间**（`Range`），每个区间各编一份图。整个区间都不超过上限的，换成融合算子；会超过的，保留原来的两步。上限就是切点：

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

- [上限](#max-tok)是「字节上限 ÷ 每个 token 的字节数」，再和一步最多处理的 token 数（`max_num_batched_tokens`，H100 上 `vllm serve` 默认 8192）取小；
- `_set_compile_ranges` 把这个 token 数加进区间的端点，[只有区间上界不超过上限](#range-check)的那张图才做替换。

卡数不同，切法就不同：

![vLLM v0.35.0 里新旧两份实现并存的数据结构：编译区间与每个区间的图（H100，Llama 3 8B）](/img/in-post/operators-flowing-between-libraries-ranges.svg)

**说明**：

- **两卡时没有切点**：上限 8192 个 token 正好等于一步最多处理的 token 数，所以只有 `Range(1, 8192)` 一个区间，decode 和 8K prefill 都走融合 kernel；
- 四卡时切成 `Range(1, 256)` 和 `Range(257, 8192)` 两段：decode 融合，8K prefill 落在第二段，图里保留 `vllm.all_reduce` 加 RMSNorm 两步，all-reduce 由通信层按大小选实现；
- 所以「vLLM 自己的两个 kernel 还在用吗」要看配置：贯穿例子（两卡、默认参数）里，开编译后它们一次都不会被调用；换成四卡，或者用 `LLM` 类离线跑（H100 上 `max_num_batched_tokens` 默认 16384，两卡也会切出 `Range(8193, 16384)`），较大的那段 batch 就不融合。

### 6. 小结

- 融合 all-reduce + RMSNorm 的源头是 TensorRT-LLM 的引擎内 kernel，2025-06-18 移植进 FlashInfer，之后被 SGLang（07-02）和 vLLM（07-11）接入；
- vLLM 接入时把自己的两个 kernel 留作回退，215 天后才在 `-O2` 下默认打开；
- FlashInfer 接过来的不只是 kernel，还有它要的状态：贯穿例子里每张卡几百 MiB 的工作区（`mnnvl` 约 384 MiB，`trtllm` 约 512 MiB），进程组只在创建它时用一次；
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
| vLLM 的 custom all-reduce | 2025-04-17 被改编进 FlashInfer，但两个引擎都不调用这一份；能顶替它的是工作区式的 `allreduce_fusion` | 一半：2026-08-20 起 vLLM 默认先用 `allreduce_fusion`，H100 两卡接 64 MiB 以内、四卡接 2 MiB 以内 | 没有：四卡时 2 到 8 MiB 的消息、FlashInfer 用不了的硬件仍走它 |

Table: 三个算子在下沉三步上走到了哪里（vLLM v0.35.0）

**一个算子到第三步才算真的下沉了**：库里有了只说明多了一份实现；引擎切过去才开始受益；引擎删掉自己的那一份，维护负担才真的转移出去。

### 2. PagedAttention 走完了三步

vLLM 这个项目最早就是因 PagedAttention 出名的。它的第一个分页 attention kernel 是 2023-03-01 的提交「Implement `single_query_cached_kv_attention` kernel (#3)」，后来演变成 `paged_attention_v1` / `v2`，放在 `csrc/attention/` 下。

#### 第一步：库里有了

FlashAttention 加入了 `block_table` 参数，可以按块表读分页的 K、V；FlashInfer 用 CSR 三数组描述分页（两种接口的例子见[《算子的放置判据》](/operator-placement-criteria.html#3-把无状态的部分拆出去attention-的读路径)）。读分页 KV 的契约从「vLLM 私有的布局」变成了「布局由块表这个显式参数描述」，库可以实现它而不知道 vLLM 的调度器。

#### 第二步：引擎切过去

2024-05-08（#4686），vLLM 改用自己组织下的 FlashAttention 分支；到 v0.35.0，Hopper 上默认是 `FLASH_ATTN`，Blackwell 上是 `FLASHINFER`。自己的 PagedAttention kernel 仍留在仓库里，测试和基准都还在。

#### 第三步：引擎删掉自己的

2026-07-02 的提交「Delete PagedAttention (#47361)」删掉了 CUDA 构建里的这组 kernel：

| 文件 | 改动 |
|---|---|
| `csrc/libtorch_stable/attention/attention_kernels.cuh` | 删除 667 行 |
| `csrc/libtorch_stable/attention/paged_attention_v1.cu`、`paged_attention_v2.cu` | 删除 190 行、202 行 |
| `csrc/libtorch_stable/torch_bindings.cpp`、`ops.h` | 去掉两个算子的注册与声明 |
| `vllm/_custom_ops.py` | 删除 94 行 Python 封装 |
| `tests/kernels/attention/test_attention.py`、`benchmarks/kernels/benchmark_paged_attention.py` | 测试与基准改写 |
| `CMakeLists.txt` | 从源文件列表里去掉两个 `.cu` |

Table: Delete PagedAttention（#47361）的改动：9 个文件，删除 1472 行、新增 90 行

#### 切过去到删除隔了 785 天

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

#### 三份副本，没有一个引擎切到库里那份

vLLM 的 custom all-reduce 走的是另一条路。它的 kernel 先被别人复制了两次：

- SGLang 的 `custom_all_reduce.cuh` 写着「Adapted from vllm v0.8.2」，两边之后各自维护（[《算子的放置判据》](/operator-placement-criteria.html#2-跨框架复用)）；
- FlashInfer 在 2025-04-17 的提交「SM-constraint Communication Kernels (#994)」里加入一份，现在的文件是 `include/flashinfer/comm/vllm_custom_all_reduce.cuh`，开头两行：

```cpp title="include/flashinfer/comm/vllm_custom_all_reduce.cuh：开头的来源说明（FlashInfer 0.7.6.post1）"
// flashinfer: adapted from sglang + vllm code
// refer to: https://github.com/vllm-project/vllm/blob/v0.8.2/csrc/custom_all_reduce.cuh
```

FlashInfer 这一份是为了支持 Nanoflow 的「限定 SM 数的通信 kernel」加的，FlashInfer 自己的 `ulysses.py` 用它。vLLM 和 SGLang 都不调用它。三份代码的来源和使用方：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：vLLM custom all-reduce 的三份副本：从哪里复制、谁在调用（vLLM v0.35.0、SGLang v1.0.1、FlashInfer 0.7.6.post1）
flowchart TB
    SRC["<b>vLLM v0.8.2 的 csrc/custom_all_reduce.cuh</b><br/>• 复制的源头"]
    V["<b>vLLM v0.35.0：csrc/custom_all_reduce.cuh</b><br/>• 364 行，继续在 vLLM 里演进<br/>• 调用方：CudaCommunicator.all_reduce"]
    S["<b>SGLang v1.0.1：custom_all_reduce.cuh</b><br/>• 在 python/sglang/kernels/aot/csrc/allreduce/ 下<br/>• 799 行，开头写着 Adapted from … v0.8.2<br/>• 已退为回退，默认是自己重写的 CustomAllReduceV2"]
    F["<b>FlashInfer 0.7.6.post1：vllm_custom_all_reduce.cuh</b><br/>• 在 include/flashinfer/comm/ 下<br/>• adapted from sglang + vllm code<br/>• 调用方：FlashInfer 自己的 ulysses.py"]
    SRC -- "原地演进" --> V
    SRC -- "复制后各自改" --> S
    SRC -- "复制后各自改" --> F
```

**复制不是下沉**：代码到了领域库，但原来的引擎没有切过去，维护负担没有减少，反而多出两份要各自修 bug 的副本。

#### 顶替它的是另一个 kernel

融合用的 `allreduce_fusion` 有一个只做 all-reduce、不加残差也不归一化的模式，不需要登记输入地址。vLLM 用它接管单独的 all-reduce，分了两步：

| 日期 | 版本 | `VLLM_ALLREDUCE_USE_FLASHINFER` | 512 KiB 的消息（两卡、不开编译，decode 64 个 token）走谁 |
|---|---|---|---|
| 2026-02-26 起 | v0.28.0 及以前 | 默认 0 | vLLM 的 custom all-reduce |
| 2026-08-20 起（#52998） | v0.29.0 及以后 | 默认 1 | FlashInfer 的 `allreduce_fusion`，只做 all-reduce |

Table: vLLM 单独的 all-reduce 改用 FlashInfer 的两步（H100）

**说明**：

- 这又是「先可选、再默认」，间隔 175 天，和融合 kernel 的 215 天是同一套做法；
- 顶替只到一半，剩下多少看卡数：H100 两卡时 64 MiB 以内都归 FlashInfer，custom all-reduce 轮不到；四卡时 FlashInfer 只接 2 MiB 以内，2 到 8 MiB 仍是 custom all-reduce，更大的交给 PyTorch 对称内存或 NCCL（[《推理侧算子》](/inference-side-operators.html)列了整条顺序）。A100 不在 FlashInfer 的上限表里，也还靠它。所以 vLLM 自己的 kernel 还不能删；
- 沉下去的不是 vLLM 的那份代码，而是「两张卡把一个张量加起来」这件事。**契约相同，换一个更适合放在库里的实现，也是下沉**。

### 4. 两个 all-reduce，为什么一个沉得下去、一个沉不下去

融合 all-reduce 和 custom all-reduce 都是「几张卡把一个张量加起来」，差别在契约里带不带引擎的状态：

| | custom all-reduce | 融合 all-reduce |
|---|---|---|
| 对端读写哪里 | 直接读你的输入张量，省一次拷贝 | 先拷进工作区，对端只读写工作区 |
| 地址什么时候交换 | CUDA Graph 录完，才知道图里用了哪些地址，由 vLLM 在 `CustomAllreduce.capture()` 退出时统一登记 | 创建工作区时一次 |
| 库替引擎做得了吗 | 做不了：库不知道引擎什么时候录完图 | 做得了：每次调用只传张量 |

Table: 两种 all-reduce 的契约里各带什么状态

**所以融合 all-reduce 能沉进 FlashInfer，custom all-reduce 的副本却留在各自的引擎里**。2026-08-20 之后 vLLM 用来顶替它的，也正是不带状态的那一种。登记地址的代码和两边的地址图，见[《算子的放置判据》](/operator-placement-criteria.html#5-custom-all-reduce留在引擎)。

状态能不能拆出来只是前提。拆出来之后什么时候挪，还要看有几个使用方、引擎还改不改它、谁承担回归，第七章第 1 节一起讲。

### 5. 小结

- 下沉分三步：库里有了、引擎切过去、引擎删掉自己的；到第三步维护负担才真正转移；
- PagedAttention 走完了三步，从切过去到删除 785 天，最后 216 天只剩测试和基准在调；ROCm 的一份因为没有替代还留着；
- custom all-reduce 被复制进 SGLang 和 FlashInfer，但没有一个引擎切到库的那一份，这是复制，不是下沉；后来顶替它一半工作的是工作区式的 `allreduce_fusion`。custom all-reduce 的契约里带着引擎录 CUDA Graph 后登记缓冲区地址这一步，融合 all-reduce 的契约里没有。

## 四、上浮：引擎把外部实现拿回来维护

### 1. 四种拿回的程度

引擎用一个外部实现，拿到自己手里的程度有四种。从轻到重：

| 程度 | 做法 | 引擎能改什么 | 例子（vLLM v0.35.0 / SGLang v1.0.1） |
|---|---|---|---|
| 钉上游 | 按上游的提交或版本号构建 / 安装，不改代码 | 只能选版本 | vLLM 的 `triton_kernels`（Triton v3.5.1）；2026-09-15 以前的 DeepGEMM |
| 维护分支 | 在自己组织下 fork，按自己的节奏合并上游 | 任意改，自己发版 | vLLM 的 `vllm-project/flash-attention`、`DeepGEMM`、`FlashMLA`、`FlashKDA`、`MSA`、`DeepSelect`、`tml-fa4`；SGLang 的 `sgl-project/DeepGEMM` |
| 装好后打补丁 | 不 fork，在镜像里给已安装的包打 diff | 临时改，等上游发版 | SGLang 在 Kimi K3 镜像里给 FlashInfer 0.6.15 打的补丁（2026-07-29 到 08-12） |
| 移植进引擎 | 把 kernel 源码复制进引擎的 `csrc` 或 kernel 包 | 完全归引擎 | vLLM 从 TensorRT-LLM 移植的 `minimax_reduce_rms_kernel.cu`；SGLang 改编自 vLLM 的 custom all-reduce |

Table: 引擎拿回外部实现的四种程度

vLLM v0.35.0 的 `cmake/external_projects/` 下一共 8 个外部项目：7 个指向 `vllm-project` 组织下的仓库，只有 `triton_kernels` 直接钉上游（ROCm 构建时换成 `ROCm/triton` 的一个提交）。三个多月前的 v0.28.0 还是 5 个和 3 个。下面先看一直维护分支的 FlashAttention，再看中途改过来的 DeepGEMM。

### 2. FlashAttention 分支里多了什么

> **vLLM 为什么对 FlashAttention 维护分支？**

vLLM v0.35.0 的 `vllm_flash_attn.cmake` 钉的是 `vllm-project/flash-attention` 的 `1b32c5c`（2026-11-18）。把这个提交和上游 Dao-AILab 的 main 放在一起看：

![vLLM 的 FlashAttention 分支与上游，以及 DeepGEMM 的两种钉法（提交图）](/img/in-post/operators-flowing-between-libraries-fork-vs-pin.svg)

**说明**：

- 上半部分是 FlashAttention。分支与上游最后的共同祖先停在 2026-05-27 的 `0bbb25a`。之后的三次同步（07-13、09-04、11-05）都是把一段上游改动压成一个非合并提交带进来，最近一次改了 108 个文件，+33942 / −7102 行。git 从此分不清上游的哪些提交已经在分支里，所以共同祖先一直不动；
- 分支独有 106 个非合并提交；
- 下半部分是 DeepGEMM，本章第 3 节讲。

分支里多出的东西分三类：接口、交付方式、节奏。

#### 多出来的接口：只有 vLLM 用的参数

vLLM 源码里的 `vllm/vllm_flash_attn/flash_attn_interface.py` 是这个分支的 Python 接口，签名里有上游没有的参数：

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

#### 多出来的构建：装进 vLLM 自己的包

分支有自己的构建脚本，编出来的 kernel 装进 `vllm/vllm_flash_attn/`，用自己的包名，用户另装一个上游的 `flash-attn` 也不冲突。2026 年 7 月又把 FA2、FA3 的绑定迁到 PyTorch 的 stable ABI：编一次，就能配多个 PyTorch 版本用。

#### 自己的节奏：一年改钉 35 次

v0.35.0 之前的一年里，vLLM 把钉的提交改了 35 次，其中 3 次是回滚：一次性能优化、一次 ABI 迁移、一个新 kernel，出了问题自己就能退回去。**分支让 vLLM 按自己的节奏改 attention，不用等上游发版。**

#### 代价：与上游的同步

代价也画在本节开头那张提交图上：上游在分支之外继续前进，同步要靠人手合并或压缩同步。2026 年 5 月的三次合并上游（05-06）和 05-12 一次回滚上游改动（「Revert "expose num_splits for FA2 ..."」），都是同步的成本。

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

#### 钉上游的 160 天：代价忍得住

vLLM 不改 DeepGEMM 的 kernel，[《算子的放置判据》](/operator-placement-criteria.html)讲过，FP8 块量化 GEMM 的契约只有张量和 scale。不改 kernel 不等于没有负担，v0.28.0 的 `deepgemm.cmake` 用注释记下了 vLLM 钉上游付出的东西：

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

#### 改成分支：上游的新版本丢了两处移植

注释里写的两条出路，「等上游改」和「维护一个分支」，vLLM 一直没有选后一条。让它改主意的不是绑定，是 kernel：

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

#### SGLang 的分支：先为了交付方式

SGLang 更早就维护了分支，理由也不一样。它依赖的 `sgl-deep-gemm==0.3.0` 来自 `sgl-project/DeepGEMM`，头几个提交是「Support tvm-ffi interfaces」「Support Wheel Compilation」：先为了交付方式把绑定换成 TVM FFI（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过的跨语言接口，不依赖 CPython 的私有符号）、单独发 wheel，后来才加自己的 kernel。

| | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|
| 来源 | `vllm-project/DeepGEMM` 的 `44cba7d` | `sgl-project/DeepGEMM` 的 tag v0.3.0（`9e63a8d`） |
| 比上游 main 多 | 41 个提交 | 109 个提交 |
| 交付 | 源码构建进 vLLM 的 wheel，一份 `_C_extension.abi3.so` | 单独的 wheel `sgl-deep-gemm==0.3.0`，TVM FFI 绑定 |
| 先为什么建分支 | 上游正式版丢了两处移植 | 换绑定、单独发 wheel |

Table: 两个引擎各自的 DeepGEMM 分支

**只差交付方式时，可以先钉上游，把代价记成待办；要的 kernel 上游不带，而且以后还会不断要改，就该维护分支。** DeepGEMM 在五个月里从前一种变成了后一种。

### 4. 临时拿回：补丁与移植

维护分支是长期的拿回。还有两种更轻、也更临时的做法。

#### 装好后打补丁：SGLang 的 14 天

SGLang 在 2026-07-29 加入 Kimi K3 镜像的提交（#32760）里，需要 FlashInfer 的 [CuTe DSL](# "tip: NVIDIA CUTLASS 4 提供的 Python 写 kernel 的方式：用 Python 描述 CuTe 的布局与分块，运行时 JIT 编译成 GPU 代码。") [MLA](# "tip: Multi-head Latent Attention，DeepSeek V2 起使用的 attention：K、V 先压成一个低维潜向量存进 KV cache，计算时再展开，KV cache 小得多。") decode 上下文并行，而当时钉的 0.6.15.post1 里没有。它没有 fork FlashInfer，而是在 `docker/Dockerfile` 里把一份 5639 行的 diff 打进已安装的 FlashInfer：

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

2026-08-12，FlashInfer 0.6.17 发布两天后，SGLang 用一个提交（#33997）做了两件事：升级到 0.6.17，删掉这份补丁和一个 528 行的本地副本，合计 6496 行。提交说明没写为什么能删，从升级和删除放在一起推断，0.6.17 已经包含这些改动（本文未逐行核对）。补丁活了 14 天：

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

#### 移植进引擎：只服务一个模型的变体

库里没有、也不打算有的变体，引擎直接拿源码。MiniMax 模型就需要一个特别的：它对 Q、K 做 RMSNorm，而张量并行把 head 切到了几张卡上，平方和要先跨卡加起来才能归一化。vLLM 在 2026-04-11（#37045）把 TensorRT-LLM 的这个变体复制进自己的 `csrc/minimax_reduce_rms_kernel.cu`。SGLang 也有同类的东西：一个只给 Kimi K3 用的融合 all-reduce。

**通用的融合 all-reduce + RMSNorm 沉进了 FlashInfer，只服务一个模型的变体留在引擎里**：同一类算子，按复用面分到两层。

> [!NOTE] Java 经验参照：给依赖打补丁、重定位包名
>
> Java 后端工程师处理过同样的选择，从轻到重：
>
> - 在 `pom.xml` 里钉一个版本，等上游修；
> - fork 下来，发一个 `1.2.3-company.1` 到私有 Nexus；
> - 用 Maven Shade 插件把整个依赖改到自己的包名下，和用户另装的原版互不干扰。vLLM 把 FlashAttention 分支装到 `vllm/vllm_flash_attn/`，就是这一种。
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

把 vLLM v0.35.0 和 SGLang v1.0.1 依赖的几个算子库按库对齐：

![vLLM v0.35.0 与 SGLang v1.0.1 依赖同一组算子库的方式](/img/in-post/operators-flowing-between-libraries-pins.svg)

**说明**：

- 四个库没有一个钉得一样：PyTorch 差一个小版本，FlashInfer 差一个版本（0.7.6.post1 与 0.7.7），DeepGEMM 与 FlashAttention 各用各的分支；
- 中间的 FlashInfer 本身就是几次流动的终点：`trtllm_ar.py` 来自 TensorRT-LLM，`vllm_ar.py` 来自 vLLM，`deep_gemm.py` 改编自 DeepGEMM。所以 DeepGEMM 在这张图里出现三次：vLLM 的分支、SGLang 的分支、FlashInfer 改编的一份；
- [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)讲过，Python 原生扩展在一个环境里只能装一个版本，所以这两个引擎装不进同一个环境；钉版本这件事本身是[《依赖、构建与交付》](/dependencies-build-and-delivery.html)的内容。

### 2. 同一个 kernel，两份接入代码

#### 接入点与参数的差别

两个引擎调用的是同一个 `flashinfer.comm.allreduce_fusion`，接入代码却各写各的：

| | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|
| 在哪里换 | 编译时，在计算图里替换 | 每次调用时，在 RMSNorm 里判断 |
| 默认开不开 | 开（H100 或 Blackwell、多卡、装了 FlashInfer） | **H100 上不开**，要用户传 `--flashinfer-allreduce-fusion-backend`；多卡 Blackwell 上看模型，名单里的 22 个架构（DeepSeek V3、Qwen3 MoE、gpt-oss 等）、Mistral Large 4 与 MiMo V2 自动打开，Llama 不在名单里 |
| H100 单机用哪个后端 | 先试 `mnnvl`，建不起来退 `trtllm` | 打开时传 `auto`，选 `trtllm` |
| 一步最多多少 token 还融合 | 8192（两卡，Llama 3 8B） | 2048 |
| 结果写到哪 | 写回输入张量 | 新分配两个张量 |

Table: 两个引擎接入同一个融合 all-reduce 的主要差别（完整对照见附录）

「默认开不开」这一行，两个引擎在 H100 上给了相反的答案。SGLang v1.0.0 还会在 H100 上自动打开，v1.0.1 去掉了，源码里留的理由是：在 H200 上测过的几个 MoE 模型，自己的 custom all-reduce 加「残差加法与 RMSNorm 合成一个」的 kernel，和融合 all-reduce 一样快或更快。**同一个库 kernel 值不值得默认用，取决于引擎手里的旧实现有多快**，别的引擎的默认值不能照搬，要在自己的模型和卡上测。

累加精度也曾经不同：SGLang v0.5.19 用 bf16 累加，v1.0.0 起才改成和 vLLM 一样用 fp32。两张卡时没有区别，因为只加一次；四张卡时就可能不同，例如 256 + 1 + 1 + 1，bf16 每加一次舍入一次，得 256，fp32 加完再舍入得 260。**换引擎对数值时，要先对参数**。

#### one-shot 与 two-shot 是什么

这个 kernel 内部有两种加法，按消息大小选：

![one-shot 与 two-shot：两张卡把 4 个数加起来](/img/in-post/operators-flowing-between-libraries-one-two-shot.svg)

**说明**：one-shot 一轮就完，适合小消息。two-shot 多一轮，但每张卡只加一部分；卡越多越划算：四张卡、每卡 4 个数时，one-shot 每张卡要发 12 个数，two-shot 只要 6 个。

#### 同样多的 token，两边走法不同

谁来选 one-shot、门槛在哪，随引擎和后端变：

| 谁在选 | 比较的量 | 门槛 | 贯穿例子折合 token 数 |
|---|---|---:|---:|
| vLLM，`mnnvl` 后端：交给 FlashInfer | token 数 × hidden × 卡数 × 2 字节 | 1 MiB | 64 |
| vLLM，`trtllm` 后端：vLLM 自己的表 | token 数 × hidden × 2 字节 | 32 MiB | 4096 |
| SGLang，`trtllm` 后端：交给 FlashInfer | token 数 × hidden × 2 × 卡数 × 2 字节 | 512 MiB | 16384 |

Table: 不超过多少用 one-shot（H100，TP=2，hidden 4096，bf16）

代进四种大小：

| 本步 token 数 | 输入张量 | vLLM，`mnnvl`（先试） | vLLM，`trtllm`（回退） | SGLang（打开融合后，`trtllm`） |
|---:|---:|---|---|---|
| 64 | 512 KiB | one-shot（正好 1 MiB） | one-shot | one-shot |
| 2048 | 16 MiB | two-shot（32 MiB > 1 MiB） | one-shot（16 MiB ≤ 32 MiB） | one-shot（64 MiB ≤ 512 MiB） |
| 4096 | 32 MiB | two-shot | one-shot（正好 32 MiB） | 不融合：超过 2048 个 token |
| 8192 | 64 MiB | two-shot | two-shot（64 MiB > 32 MiB） | 不融合 |

Table: 同一步 token 数在两个引擎里的走法（H100，TP=2，Llama 3 8B；括号里是与各自门槛比较的量）

两个引擎从接入点到这个 kernel 的路径：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：同一个 allreduce_fusion 的两条接入路径（H100，TP=2，Llama 3 8B）
flowchart TB
    subgraph VL["vLLM v0.35.0：编译期决定换不换"]
        direction TB
        V1["<b>AllReduceFusionPass（编译期）</b><br/>• all_reduce + fused_add_rms_norm 换成一个自定义算子<br/>• 区间上限 min(64 MiB ÷ 8 KiB, 8192) = 8192 个 token"]
        V2["<b>call_trtllm_fused_allreduce_norm（运行期）</b><br/>• 取工作区：先 mnnvl，建不起来用 trtllm<br/>• mnnvl：one-shot 还是 two-shot 交给 FlashInfer<br/>• trtllm：≤ 32 MiB 用 one-shot<br/>• norm_out=None：结果写回输入"]
        V1 --> V2
    end
    subgraph SG["SGLang v1.0.1：调用时决定换不换"]
        direction TB
        S1["<b>RMSNorm.forward_with_allreduce_fusion</b><br/>• Llama：用户先传 --flashinfer-allreduce-fusion-backend<br/>• 本步 ≤ 2048 个 token 才进来<br/>• max_token_num = max(本步 token 数, 2048)"]
        S2["<b>flashinfer_allreduce_residual_rmsnorm</b><br/>• ensure_workspace_initialized：_FixedTorchDistBackend<br/>• use_oneshot=None：交给 FlashInfer 选<br/>• empty_like 新分配两个输出"]
        S1 --> S2
    end
    K["<b>flashinfer.comm.allreduce_fusion（FlashInfer）</b><br/>• pattern=kARResidualRMSNorm<br/>• 一个 kernel 做 all-reduce、加残差、RMSNorm"]
    V2 -- "mnnvl 或 trtllm" --> K
    S2 -- "trtllm" --> K
```

**同一个函数，8192 个 token 的预填充块在 vLLM 里是一次 two-shot 融合，在 SGLang 里是两个 kernel**。排查两边性能差异时，先看各自用了哪个后端（vLLM 的日志是 `Initialized FlashInfer Allreduce norm fusion workspace with backend=…`），再按本步 token 数查上面的表，最后才去比 kernel。

#### 各自的绕行：SGLang 修了 FlashInfer 的广播

上图里 SGLang 用的是自己的子类 `_FixedTorchDistBackend`，它的文档字符串写明了要绕开的两处问题：

```python title="python/sglang/srt/layers/flashinfer_comm_fusion.py：给 FlashInfer 的通信后端打的补丁（SGLang v1.0.1，节选）"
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

#### 两个版本差一个提交

vLLM v0.35.0 钉 0.7.6.post1（12-03），SGLang v1.0.1 钉 0.7.7（12-10）。两个版本只隔一周，中间却有 235 个提交。落在融合 all-reduce 这几个文件上的（`trtllm_allreduce_fusion.cuh`、`trtllm_ar.py`、`allreduce.py`），功能上的改动只有一个：#9949，把清零的偏移改成 64 位计算。

`trtllm` 后端的工作区里有三份同样大的缓冲区，轮流使用：每次调用写其中一份，同时把两次以前用过的那一份清回空。要清的那一份从哪里开始，用「第几份 × 每份多大」算，0.7.6.post1 里这个乘积是 32 位整数。拿 8 张卡、隐藏维度 8192、一次最多 8192 个 token、bf16 来算：

| 量 | 算式 | 结果 |
|---|---|---:|
| 每份缓冲区 | 8 卡 × 8192 token × 8192 × 2 字节 | 2³⁰ 字节（1 GiB） |
| 第 2 份（从 0 数）的起点 | 2 × 2³⁰ | 2³¹ |
| 32 位有符号整数最大能表示 | — | 2³¹ − 1 |

Table: 清零偏移什么时候超出 32 位整数

乘积刚好越界，变成负数，清到了别的地址；该清的那一份还留着旧值，下一次用到它时，旧值被当成「对方已经送到」。**结果是错的，而且不报错**：这个提交的测试里，去掉修复后，第 5 次调用的 131072 个数错了 126669 个。

两个引擎的默认配置都碰不到它：八卡以内，vLLM 在 H100 上的融合上限和 SGLang 的 2048 个 token，都让每份缓冲区远小于 1 GiB。自己直接调 `allreduce_fusion`、把 `max_token_num` 开得很大时才会碰到，这时 0.7.6.post1 会出错，0.7.7 不会。

再往前，这几个文件上还有两个 11-16 合入的提交，现在两个引擎钉的版本都带上了，钉 0.7.4 的 SGLang v1.0.0 则两个都没有：

1. #9379 修 lamport 缓冲区清零的大小，下面细看；
2. #3850 给 MNNVL 后端加了分组 FP8 的融合模式：归一化之后直接量化成 FP8，每组一个 scale。

#9949 错在从哪里开始清，#9379 错在清多少。清多少，按上一轮记下的个数算；可是上一轮的「8 个」是 fp32，这一轮按 bf16 去清，只清了一半：

![lamport 缓冲区清零的大小按什么单位记（以 8 个 fp32 为例）](/img/in-post/operators-flowing-between-libraries-stale.svg)

两个引擎平常都只用一种数据类型，Python 接口也会拦住类型不符的调用，所以碰不到这个错；自己直接调底层函数时才会碰到。

#### 怎样查一个版本含不含某个提交

FlashInfer 的每个小版本各有一条从 main 分出的发布分支，补丁版本发在分支上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：FlashInfer 0.7.4、0.7.6.post1 与 0.7.7 在提交图上的位置（提交日期）
flowchart TB
    M0["<b>main：e5eda93（11-05）</b>"]
    M1["<b>main：#9379、#3850（11-16）</b><br/>• 修 lamport 清零的大小<br/>• MNNVL 后端加分组 FP8"]
    M2["<b>main：d91cc6c（11-20）</b>"]
    M3["<b>main：#9949（11-26）</b><br/>• 清零的偏移改用 64 位计算"]
    M4["<b>main：ad03a35（12-03）</b>"]
    R4["<b>0.7.4 发布分支</b><br/>• v0.7.4（11-11）<br/>• 三个提交都不含<br/>• SGLang v1.0.0 曾钉在这里"]
    R6["<b>0.7.6 发布分支</b><br/>• v0.7.6（11-25）到 post1（12-03）<br/>• 含 #9379、#3850，不含 #9949<br/>• vLLM v0.35.0 钉 post1"]
    R7["<b>0.7.7 发布分支</b><br/>• v0.7.7（12-10）<br/>• 三个提交都含<br/>• SGLang v1.0.1 钉在这里"]
    M0 --> M1 --> M2 --> M3 --> M4
    M0 -- "分出" --> R4
    M2 -- "分出" --> R6
    M4 -- "分出" --> R7
```

**说明**：

- 0.7.6.post1 比 #9949 进 main 晚七天发版，却不含它：发布分支 11-20 就分出去了，之后只挑了一部分提交过去。**版本号和发版日期都说明不了含哪些提交**，要按提交图查；
- 查法：在 FlashInfer 的完整克隆里跑 `git merge-base --is-ancestor e4e029deb v0.7.6.post1`，退出码 0 表示包含、1 表示不含。挑到发布分支上的提交哈希会变，所以退出码是 1 时，再在 `git log v0.7.6.post1` 里按 PR 号搜一遍；
- 改钉版本前列出这几个文件上新增的提交：`git log v0.7.6.post1..v0.7.7 -- <几个文件>`。本节开头那个提交就是这样列出来的。

#### 两个引擎升级都回滚过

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

前三节复用的单位都是一个库。SGLang v1.0.1 还准备了一种更细的：FlashAttention 3 的 kernel 可以单独从 Hugging Face 的 [kernel hub](# "tip: Hugging Face 上专门存放预编译 kernel 的仓库，配合 Python 包 kernels 使用：get_kernel 按仓库名和版本下载与本机 PyTorch、CUDA 匹配的构建产物并导入。") 下载，不装整个 FlashAttention。默认不走这条路，用的是 pip 包 `sgl-fa3==0.1.0.post1` 里编好的一份；`SGLANG_USE_SGL_FA3_KERNEL=0` 才去 hub，加载失败又退回 `sgl-fa3`。

好处是一个引擎可以只取它要的那个 kernel，代价是每个 kernel 各有一个版本，签名差异要逐个兜住。加载代码、锁文件与回退，见[《依赖、构建与交付》](/dependencies-build-and-delivery.html#4-运行时接入vllm-的插件与-sglang-的-kernel-hub)。

### 5. 小结

- vLLM 与 SGLang 依赖的四个库没有一个钉得一样；DeepGEMM、FlashAttention 连来源都不同；
- 同一个 `allreduce_fusion`，vLLM 在 H100 上默认打开、SGLang 默认不开；两个引擎各写接入代码、各做能力探测、各绕各的库问题；
- 钉不同版本，同一个函数里的代码不同：vLLM 钉的 0.7.6.post1 比 SGLang 钉的 0.7.7 少一处修复，工作区很大时会静默给出错的和；两边升级 FlashInfer 都有回滚。

## 六、下沉到框架：PyTorch 吸收的算子

> **框架吸收一个算子之后，上层原来的实现该怎么处理？[^q5]**

### 1. torchtitan 的 RMSNorm

torchtitan 的 RMSNorm 原来是自己写的 Triton kernel，后来换成 PyTorch 的。两个仓库的提交按日期排开：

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

torchtitan 的 Llama 3 8B 训练里，RMSNorm 的输入是 `[8192, 4096]` 的 bf16、普通连续布局，权重也是 bf16（torchtitan v0.5.0 的 `PrecisionConfig.param_dtype` 默认 `bfloat16`，FSDP 分片时参数以 bf16 参与计算）。拿它和另外两种输入走一遍这几个分支：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：rms_norm_symint 对三种输入的分支（PyTorch v2.14.0）
flowchart TB
    IN["<b>torch.nn.functional.rms_norm(x, (4096,), w)</b>"] --> C1{"channels-last 或复数"}
    C1 -- "是" --> FB["<b>rms_norm_composite</b><br/>• pow、mean、add、rsqrt、mul 几个原语<br/>• 例：复数输入"]
    C1 -- "否" --> C2{"权重与输入 dtype 相同"}
    C2 -- "不同" --> FB2["<b>rms_norm_composite</b><br/>• 例：x 是 bf16，w 留在 fp32"]
    C2 -- "相同" --> FU["<b>at::_fused_rms_norm</b><br/>• 一个融合 kernel，另返回 rstd<br/>• 例：torchtitan 的 [8192, 4096] bf16，w 也是 bf16"]
```

**说明**：

- [channels-last 布局](#cl)、复数、[权重与输入数据类型不同](#dt)三种情况，退回 `rms_norm_composite`，也就是 v2.4 起一直在的原语组合；最后才[调融合 kernel](#fused)；
- 这和第二章 vLLM 第一版融合算子的结构一样：**新实现接管它能处理的情况，旧实现留下兜底，对外的契约（`rms_norm` 的 schema）不变**；
- `_fused_rms_norm` 多返回一个 `rstd` 留给反向，是[《带反向的算子》](/operators-with-backward.html)讲过的训练契约，这里不展开。

### 3. PyTorch 吸收的其他算子

同样的事在 PyTorch 里发生过多次：

| 算子 | 原来在哪里 | 进入 PyTorch | 上层的变化 |
|---|---|---|---|
| FlashAttention | Dao-AILab 的独立库 | 2022-09-09 把源码复制进 ATen（`aten/src/ATen/native/transformers/cuda/flash_attn/`）；2025-02-26 改成 `third_party/flash-attention` 子模块，删除 5749 行复制的代码（v2.7.0） | SDPA 的 FlashAttention 后端；PyTorch v2.14.0 的子模块钉上游 `14c3779`，不维护自己的分支 |
| FlexAttention | 新写，由 `torch.compile` 生成 Triton kernel | 2024-07-16 公开 API（v2.5.0） | torchtitan 用 `FlexInnerAttention` 接入，v0.5.0 语言模型默认用的是另一种 varlen attention |
| fused AdamW | Apex、TE 各有自己的 `FusedAdam` | 2023-02-01「Implement fused adamw」（v2.0.0） | Megatron-LM 的优化器在 TE、Apex、PyTorch 之间三级回退，最后一级是 PyTorch 的 |
| RMSNorm | 训练框架各自实现 | 2024-03-27 `nn.RMSNorm`（v2.4.0），2025-07-18 融合 kernel（v2.9.0） | torchtitan 删掉自己的 |

Table: 被 PyTorch 吸收的几个算子（提交日期与首个包含它的版本）

FlashAttention 这一行，方向和第四章的 vLLM 正好相反。PyTorch 先是把源码复制进来，上游的修复要手工搬；两年半后改成子模块，升级只要改一个提交指针，代价是 CUDA Graph 下随机数的处理和原来不一样了。**vLLM 为了改动自由而维护分支，PyTorch 为了少维护而放弃复制**，两者要的东西不同。

### 4. 小结

- torchtitan 的 RMSNorm 先删掉自己的 Triton kernel、接受约 1.1% 的吞吐差距改用 `nn.RMSNorm`，四个月后 PyTorch 的融合 kernel 让它不改代码就补回来；
- 框架吸收算子时公开契约不变，融合 kernel 接管能处理的情况，原语组合留作回退；
- PyTorch 对 FlashAttention 从复制改成子模块，和 vLLM 维护分支是两个方向的取舍。

## 七、下沉与上浮的判据和代价

> **一个算子下沉之后出了回归，由谁来承担、怎样止血？[^q6]**

### 1. 什么时候该挪：四条判据随时间怎样变

一个算子该在哪一层，由[《算子的放置判据》](/operator-placement-criteria.html)的六条判据定，那是某个时间点上的读数。算子会流动，是因为读数在变。跟时间有关的是四条：

| 判据 | 在仓库历史里查什么 | 变成这样，就该下沉 | 变成这样，就该拿回或留下 |
|---|---|---|---|
| 复用面 | 别的引擎、框架什么时候开始有同一个计算 | 出现第二个使用方：融合 all-reduce + RMSNorm 先有 TensorRT-LLM，2025 年 7 月 SGLang、vLLM 都要 | 一直只有一个模型用：MiniMax 的 Q、K all-reduce + RMSNorm |
| 接口稳定度 | 引擎的私有状态什么时候从契约里拆出去；接口最近改了几次 | 状态变成显式参数：PagedAttention 的块表；或只在初始化时传一次：融合 all-reduce 的工作区 | 拆不出去：custom all-reduce 录完 CUDA Graph 要登记地址 |
| 迭代速度 | 引擎多久改一次它，要等上游几次发版 | 引擎不再改 kernel，只改上限和匹配条件 | 改得更勤：FlashAttention 一年改 35 次钉的提交；DeepGEMM 改成分支后不到三个月改了 20 次 |
| 谁承担回归 | 出问题时谁能修 kernel、谁能关开关 | 库团队修 kernel，引擎保留开关和回退（本章第 3 节） | 引擎没有回退、又不能等上游 |

Table: 四条判据随时间怎样变，各指向哪个方向

下面拿两个真实的选择逐条套一遍。

#### 例子一：2025 年 7 月，vLLM 要不要改用 FlashInfer 的融合 kernel

- 复用面：TensorRT-LLM 写了它，FlashInfer 06-18 移植、06-30 随 v0.2.7 发布，SGLang 07-02 已经接入。不止一个使用方；
- 接口稳定度：契约是张量加一个工作区，进程组只在创建工作区时用一次，不碰引擎的录图流程（第三章第 4 节）；
- 迭代速度：vLLM 要改的是上限和匹配模式，这些在 vLLM 自己的 pass 里；kernel 本身不需要 vLLM 改；
- 谁承担回归：FlashInfer 修 kernel；vLLM 保留自己的两个 kernel，出问题能关掉；
- 结论：**下沉，但保留回退、先做成可选**。这正是 #20691 的做法，215 天后才默认打开。

#### 例子二：2026 年 4 月，MiniMax 的跨卡 RMSNorm 放哪

MiniMax 对 Q、K 做 RMSNorm 之前，要先跨卡 all-reduce 平方和。

- 复用面：只有 MiniMax 一族模型需要（经 `layers/minimax_rms_norm/rms_norm_tp.py` 调用）；
- 接口稳定度：输入是这个模型把 Q、K、V 拼在一起的投影输出，还要传本卡上 Q、K 各占多宽，契约和这个模型的注意力结构绑在一起；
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

#### 各有多大

无论往哪个方向挪，都会付出下面三种代价：

| 代价 | 本文的例子 | 量级 |
|---|---|---|
| 双份维护 | vLLM 的 custom all-reduce 在 vLLM、SGLang、FlashInfer 各有一份；融合 all-reduce 下沉后 vLLM 仍维护自己的两个 kernel 作回退 | 每份各修各的 bug；SGLang 的 custom all-reduce 799 行，vLLM 的 364 行（[《算子的放置判据》](/operator-placement-criteria.html#2-跨框架复用)） |
| 版本错配 | vLLM 钉 FlashInfer 0.7.6.post1、SGLang 钉 0.7.7；FlashAttention 分支与上游的共同祖先停在 05-27 | 同一个函数在两个引擎里代码不同，一边有的修复另一边没有；分支最近一次同步 +33942 / −7102 行 |
| 跨仓库调试 | vLLM 为 flashinfer#1223 写的 PDL 完成时机绕行；SGLang 的 `_FixedTorchDistBackend` | 现象在引擎里，原因在库里，修复要等库发版、引擎改钉版本 |

Table: 下沉与上浮的三种代价

#### 例子：DeepSeek V3 NVFP4 出错，引擎先止血

融合 all-reduce 在 2026-02-11 默认打开，四天后 vLLM 发现它在 DeepSeek V3 的 NVFP4 量化上出错。vLLM 先在引擎这一侧止血，按模型和量化格式关掉默认值：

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

- 第一问是状态：带着引擎私有状态的算子沉下去，代价最高（[《算子的放置判据》](/operator-placement-criteria.html#2-为什么状态耦合优先)）；融合 all-reduce 能下沉，是因为进程组在工作区创建时传一次；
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

#### ① 判断何时迁

本章第 1 节例子一套过了四条判据。除此之外还要三个工程上的前提：库发了能钉住的版本（v0.2.7，06-30）；目标硬件在库的支持范围里（07-14 起 H100 可用）；在引擎自己的形状上有收益。前两个在 07 月就满足了，第三个靠后面的对拍和基准慢慢证明。

#### ② 接口适配

旧实现是 vLLM 的两个算子，新实现是 FlashInfer 的一个 Python 函数，中间要一层适配。vLLM 把它注册成自己的自定义算子：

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

- 换一种做法会坏在哪：假如适配层让 FlashInfer 写进新分配的 `norm_out`，而 `replacement` 仍按原地语义把 `allreduce_in` 当结果返回，图里后面的节点读到的就是 all-reduce 前的部分和。用第二章那组数，GPU 0 会把 [1, 2] 当成 RMSNorm 的输出往下传，而不是 [1.398, 0.232]。这类错不报错，只在对拍时显形；
- 库的接口会变，适配层还要探测：导入时检查 `allreduce_fusion` 与 `create_allreduce_fusion_workspace` 两个函数都在，才把 `flashinfer_comm` 设成非空。2026-02-09 的 #33985 从旧的 `trtllm_allreduce_fusion` 换到这两个统一接口，改的就是这一层。

#### ③ 双实现对拍

新旧两条路径同时存在，正好拿旧的当参考。vLLM 的单元测试拿一个带 4 个 all-reduce 的小模型，不编译跑一遍（旧路径），用带 `AllReduceFusionPass` 的后端编译后再跑一遍（新路径），两份输出比较：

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

- [容忍度](#tol)是 atol、rtol 都取 0.01。代入第二章那组数的第一个输出 1.3984375：允许差 0.01 + 0.01 × 1.3984 = 0.02398，bf16 在这里一格是 0.0078125，所以**差 3 格以内算通过，差 4 格失败**（`assert_close` 实测：1.421875 通过，1.4296875 报错）；
- 光比数值不够，还要[数替换了几处](#count)：模型里有 4 个 all-reduce，`matched_count` 必须是 4，并检查替换后的图里只剩 `flashinfer_trtllm_fused_allreduce_norm`。**换一种做法会坏在哪**：只比数值、不数替换，假如 pattern 因为某次重构一处也没匹配上，编译后的图和不编译完全一样，`assert_close` 必然通过，测试是绿的，新实现却一次也没被调用；
- 端到端测试 `tests/compile/fusions_e2e/test_tp2_ar_rms.py` 在两卡上跑真实模型的缩小版（4 层、随机权重），从日志里用正则 `allreduce_rms_fusion.py:\d+] Replaced (\d+) patterns` 取替换次数，Llama 3 8B 期望 `n_layers * 2 + 1`，32 层就是第二章第 1 节算的 65；
- 性能对拍用 #24248 加入的基准，两卡上比融合与不融合在贯穿例子形状上的时间：`torchrun --nproc_per_node=2 benchmarks/kernels/benchmark_fused_collective.py --num-tokens 64 8192 --hidden-dim 4096`。`FI_ALLREDUCE_FUSION_MAX_SIZE_MB` 那张上限表就是按这类基准调出来的。

#### ④ 切换开关

开关是 `PassConfig.fuse_allreduce_rms`，有三层：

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

节选省略了两处：批不变模式（`VLLM_BATCH_INVARIANT`）下直接返回假的检查，以及 ROCm 的分支。

**说明**：

- 这个开关有三种状态：用户开、用户关、**用户没说**（`None`）。只有没说时，才由优化级别填上面这个函数的结果。第 3 节的止血代码靠的就是它：没说的才关，用户自己打开的只打警告。如果只有开、关两种，就分不清「用户关掉了」和「用户没设置」，会把用户的选择一起覆盖掉；
- 用户的开关在命令行上：`vllm serve <模型> -cc.pass_config.fuse_allreduce_rms=False`，等价于 `--compilation-config '{"pass_config": {"fuse_allreduce_rms": false}}'`（vLLM v0.35.0 的 `docs/design/fusions.md`）。排查问题时，这一行就是在新旧实现之间切换的开关；
- 默认打开的范围改过几次：最初是 9.0 及以上都开；四天后收窄到 9.0 和 10.0，并按模型关掉 DeepSeek V3 的 NVFP4；到 v0.35.0 放宽成 10.x 一族，同时批不变模式下不融合，因为融不融合取决于这一步有多少 token。

#### ⑤ 删除旧实现：还没有发生

这次迁移不会走到这一步，因为旧的两个 kernel 不只是融合 all-reduce 的回退：

| 配置（vLLM v0.35.0） | all-reduce 走谁 | 加残差 + RMSNorm 走谁 |
|---|---|---|
| H100、TP=2、`-O2`（贯穿例子） | FlashInfer 融合 kernel | 同左，融在一起 |
| H100、TP=4，257 到 8192 个 token | 通信层按大小选：不到 8 MiB 是 custom all-reduce，再大是对称内存或 NCCL | 编译出的 RMSNorm |
| 不开编译（`-O0`、`--enforce-eager`） | 通信层按卡数和大小选：H100 两卡 64 MiB 以内是 FlashInfer；四卡 2 MiB 以内是 FlashInfer，到 8 MiB 是 custom all-reduce | `vllm_c` provider，调 `_C.fused_add_rms_norm` |
| TP=1 | 没有 all-reduce | 同上一行（开编译时由编译出的 RMSNorm 承担） |
| A100（capability 8.0） | `enable_allreduce_rms_fusion` 返回假，不融合 | 同上 |

Table: vLLM v0.35.0 里旧实现仍在承担的配置

**说明**：

- custom all-reduce 是 H100 四卡时 2 到 8 MiB 那一段的实现，也是 FlashInfer 用不了时的回退；`_C.fused_add_rms_norm` 是不开编译时的 RMSNorm 实现，**它们的主业不是回退**。迁移只拿走了它们在「两卡、开编译、Hopper / Blackwell」这一格里的工作；
- 对照 PagedAttention：它被删，是因为默认后端换掉之后，它在任何配置里都不再是主实现，最后 216 天只剩测试和基准调用。**一个旧实现能删的条件，是它只剩下「回退」这一个角色，并且这个回退也有了别的去处**；
- 所以这次迁移的终点不是删除，而是让旧 kernel 退回到它在别的格子里的主业。真要删，删的是适配层：哪天 vLLM 决定不再用 FlashInfer 的融合 kernel，要拆的是 `AllReduceFusionPass` 和 `flashinfer_all_reduce.py` 里为它建工作区的那部分。

### 6. 迁移后的三类坑

新旧实现并存、跨两个仓库，出问题时现象在引擎里，原因可能在库里、在适配层里，也可能在版本上。先按这个顺序定位：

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

#### 坑一：数值不一致

- **症状**：2026-05-20 的一次优化（#43103）想让小 batch 更早放下一个 kernel 开跑。之后一次只有几个 token 的形状上出现 NaN；
- **定位**：两步。大 batch 正常、小 batch 才坏，说明和按 token 数走的分支有关；用 `-cc.pass_config.fuse_allreduce_rms=False` 关掉融合，NaN 消失，问题就在融合这条路上。再对照最近的改动，找到这个参数；
- **原因**：Hopper 起，一个 kernel 可以提前发信号，让下一个先开跑（[PDL](# "tip: Programmatic Dependent Launch，Hopper 起的一种启动方式：后一个 kernel 不必等前一个整体结束，收到信号就启动。")）。信号发早了，下一个 kernel 就读到没写好的缓冲区：

![完成信号发早了，下一个 kernel 读到没写好的数据（长度是示意）](/img/in-post/operators-flowing-between-libraries-early-signal.svg)

- **修法**：2026-06-18 的 #45448 让 one-shot 一律写完再发信号。从引入到修复 29 天，只改了适配层的一行参数，没有等 FlashInfer 发版。这个参数（`trigger_completion_at_end`）只对 `trtllm` 后端起作用，`mnnvl` 忽略它。

第 3 节的 DeepSeek V3 NVFP4 则相反：问题在库里，引擎这边只能按条件关默认值，等 FlashInfer 0.6.4 修好再打开。**同样是数值问题，出在适配层的引擎自己修，出在 kernel 里的只能关开关、等库发版**。

#### 坑二与坑三：没有报错，只是慢

新实现没被用上，引擎悄悄走了旧路。原因有两类：**版本错配**，装的 FlashInfer 不是引擎钉的那个，太旧就没有要用的函数；**静默回退**，工作区建不起来，引擎自动停用融合。两类的症状一样，按下面的顺序查，贯穿例子（两卡、32 层）的期望值写在每一步里：

**1、数替换次数。** 用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，在日志里找 `Replaced N patterns`。每张卡、每个做了替换的编译区间各打一行，N 应当是 2 × 层数 + 1，所以期望看到两行 `Replaced 65 patterns`。数对了，新实现就在用，慢的原因在别处。

**2、没有这一行，或 N 是 0，看 pass 停用的原因。** 三条日志各指向一类原因：

| 日志里有 | 说明 | 怎么修 |
|---|---|---|
| `Flashinfer is not installed or comm module not found, skipping allreduce fusion pass` | 版本错配：导入时没找到 `allreduce_fusion` 等函数 | 第 3 步 |
| `Failed to initialize Flashinfer allreduce workspace. Flashinfer allreduce-norm fusion will be disabled.` | 静默回退：两种后端的工作区都建不起来 | 往前找 `Failed to initialize FlashInfer All Reduce workspace: …`，里面有具体的报错 |
| `falling back to trtllm backend for single node` | 只是从 `mnnvl` 换到 `trtllm`，融合还在 | 不用修；机器本该有 NVSwitch 多播时才查硬件 |

Table: 融合没生效时的三条日志（vLLM v0.35.0）

**3、对版本。** `pip show flashinfer-python`，和 vLLM 的 `requirements/cuda.txt` 里钉的 `flashinfer-python==0.7.6.post1` 比，不一样就装回钉的版本。

版本错配还有一种表现不是慢，是录 CUDA Graph 时卡住：`mnnvl` 后端依赖 FlashInfer 0.6.12 起的一处修复（vLLM issue #35772），手动装了更旧的就会碰到。一时装不回，用 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm` 绕开，或者关掉融合。补丁也属于这一类：SGLang 那份 diff 只对 0.6.15 有效，`patch --dry-run` 让错配在构建镜像时就失败。

#### 上线前：让静默的回退出声，让旧路径一直有人走

- **新实现有没有被用上，当成一项检查**：像端到端测试那样数一遍替换次数，不对就不上线；
- **旧路径要一直被执行**：第 ③ 步的单测每次都拿不融合的路径当参考跑一遍，它才不会在没人走的时候悄悄坏掉。**回退路径要么被测试持续执行，要么就当它已经坏了**；
- **先查自己的并行配置**：v0.35.0 的 `docs/design/fusions.md` 写明 TP+DP、TP+PP 组合下这个融合目前是坏的（issue #34458、#35426），而默认值仍会打开它，要用户显式关掉。

### 7. 小结

- 什么时候挪，看四条判据怎样变：复用面、接口稳定度、迭代速度、谁承担回归；上浮的理由是打补丁、钉提交、发版节奏和交付方式；
- 三种代价：双份维护、版本错配、跨仓库调试；
- 下沉之后的回归由库修 kernel、引擎关开关；能止血的前提是引擎留着回退路径；
- 一次迁移五步：判断何时迁、接口适配（自定义算子、参数与原地语义逐个对应、接口探测）、双实现对拍（数值容差加替换次数，再加基准）、三态开关、删除旧实现；旧实现只剩回退这一个角色时才能删；
- 三类坑：数值不一致（先关开关二分新旧路径，适配层的问题引擎自己修）、版本错配（对钉的版本，看探测和后端选择的日志）、静默回退（数 `Replaced N patterns`，用测试持续执行回退路径）。

## 八、本文小结

1. **一个融合算子经过三个仓库**：源头是 TensorRT-LLM，2025-06-18 移植进 FlashInfer，7 月被 SGLang 和 vLLM 接入，215 天后才在 vLLM 里默认打开。旧的两个 kernel 没有删：两卡默认配置下全部融合，四卡时 256 个 token 以上仍走分开的两步。FlashInfer 接过 kernel，也接过了它要的状态：两卡、8192 个 token 时，每张卡的工作区 `mnnvl` 后端约 384 MiB，`trtllm` 约 512 MiB。
2. **下沉分三步**：库里有了、引擎切过去并保留回退、引擎删掉自己的。PagedAttention 走完了三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；vLLM 的 custom all-reduce 被复制进 SGLang 与 FlashInfer，但没有引擎用库里的那份副本，这是复制，不是下沉；2026-08-20 起顶替它一半工作的，是工作区式的 `allreduce_fusion`。
3. **拿回有四种程度**：钉上游、维护分支、装好后打补丁、移植进引擎。vLLM v0.35.0 的 8 个外部项目里 7 个用自己组织下的仓库，1 个钉上游。
4. **FlashAttention 一直是分支，DeepGEMM 中途改成分支**：前者因为 vLLM 一直在改它，一年改 35 次钉的提交；后者先钉上游 160 天，直到上游的正式版丢了 vLLM 要的两处移植，才改成分支。
5. **跨引擎复用时 kernel 一份、接入代码两份**：vLLM 在编译 pass 里替换、先试 `mnnvl` 后端，SGLang 在模型层调用、H100 单机用 `trtllm`，one-shot 的门槛从 64 个 token 到 16384 个不等；能力探测、对库问题的绕行各写各的；钉的版本不同，同一个函数在 SGLang 钉的 0.7.7 里比 vLLM 钉的 0.7.6.post1 多一处修复。H100 上默认开不开，两个引擎也不同：vLLM 开，SGLang v1.0.1 不开。
6. **沉到框架时契约不变**：torchtitan 删掉自己的 Triton RMSNorm，接受约 1.1% 的吞吐差距改用 `nn.RMSNorm`，PyTorch v2.9.0 的 `_fused_rms_norm` 让它不改代码就拿到融合 kernel；`rms_norm` 对 channels-last、复数、数据类型不一致的输入退回原语组合。
7. **判据与代价**：下沉看复用面、接口稳定度、迭代速度、谁承担回归；任何方向的挪动都带来双份维护、版本错配、跨仓库调试。下沉后的回归由库修 kernel、引擎关开关，引擎留着的回退路径就是止血的那条路。
8. **迁移的五步与三类坑**：判断何时迁、接口适配、双实现对拍、三态开关、删除旧实现。旧实现只剩「回退」这一个角色时才能删。出了问题先关开关，分清是新路还是旧路，再查版本、数替换次数。

## 九、自测

1. 按「下沉三步」，融合 all-reduce + RMSNorm、CUDA PagedAttention、vLLM 的 custom all-reduce 在 vLLM v0.35.0 里各走到了哪一步？

   <details markdown="1"><summary>答案</summary>
   融合 all-reduce + RMSNorm 走到第二步：FlashInfer 有（2025-06-18），vLLM 在 `-O2`、TP > 1、H100 上默认用它（2026-02-11 起），但分开的 all-reduce 和 `_C.fused_add_rms_norm` 还在，承担不开编译、TP=1、超过上限的情况。PagedAttention 走完了三步：2024-05-08 改用 FlashAttention 分支，2026-07-02 删除 CUDA 版本（ROCm 的一份因为没有替代还在）。custom all-reduce 走到第二步的一半：FlashInfer 里那份改编自 v0.8.2 的副本没有引擎用，但 v0.29.0 起 vLLM 单独的 all-reduce 默认先用 FlashInfer 的 `allreduce_fusion`（H100 两卡接 64 MiB 以内、四卡接 2 MiB 以内）；四卡时 2 到 8 MiB 的消息仍走自己的，所以没有删。
   </details>

2. vLLM 2025-07-11 第一版的融合算子里，消息超过上限时走什么？v0.35.0 里这个回退换到了哪里？

   <details markdown="1"><summary>答案</summary>
   第一版在算子内部判断：超过 `_FI_MAX_SIZES`（TP=2 时 1 MiB）就调 vLLM 自己的 all-reduce，再调 `torch.ops._C.fused_add_rms_norm`。v0.35.0 里回退换到编译区间：`AllReduceFusionPass.is_applicable_for_range` 只在区间上界不超过 `max_token_num` 时替换，超过的区间图里保留 all-reduce 和 RMSNorm 两步，all-reduce 由通信层按大小选实现。但贯穿例子（H100、两卡、`vllm serve` 默认）里上限 64 MiB 折合 8192 个 token，正好等于 `max_num_batched_tokens`，`_set_compile_ranges` 不加切点，只有 `Range(1, 8192)` 一个区间，全部融合；四卡时上限 2 MiB 折合 256 个 token，才会切出不融合的 `Range(257, 8192)`。
   </details>

3. 贯穿例子的模型改用 TP=8，batch 128 的 decode 步里，all-reduce 后面那次 RMSNorm 由谁执行？为什么和 batch 64 不同？

   <details markdown="1"><summary>答案</summary>
   由 Inductor 生成的 Triton kernel 执行（框架与编译器层），all-reduce 由 vLLM 的通信层另外按大小选实现。H100 上 TP=8 的融合上限是 0.5 MiB，每个 token 的隐藏状态 4096 × 2 字节 = 8 KiB，上限折合 64 个 token；batch 128 超过上限，落在另一个编译区间，那个区间的图不做融合替换。batch 64 正好等于上限，仍然融合。
   </details>

4. vLLM 对 DeepGEMM 钉上游的 160 天里，付出了哪三样代价？后来为什么改成维护分支？

   <details markdown="1"><summary>答案</summary>
   代价：一是 pybind11 绑定链接 CPython 私有符号，要为每个 Python 版本各编一份 `.so`（2026-05-01 试过改成一份，第二天回滚）；二是它不在 stable ABI 上，`check-torch-abi.py` 的白名单只能放行 `third_party/deep_gemm/_C*.so`；三是上游 Python 接口会变，`vllm/utils/deep_gemm.py` 要维护兼容层，用 `getattr` 逐个探测函数。改成分支的直接原因不是这三样，而是上游 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植：留在 `nv_dev` 就升不了级，升到正式版就丢功能。分支在正式版上补五个提交，两边都要到了；前两样代价随后也在分支里消掉，兼容层还在。
   </details>

5. SGLang 在 Kimi K3 镜像里给 FlashInfer 打的补丁属于哪一种「拿回」？它活了多久，为什么能删？

   <details markdown="1"><summary>答案</summary>
   属于「装好后打补丁」：不 fork，在 Dockerfile 里把一份 5639 行的 diff 用 `patch` 打进已安装的 FlashInfer 0.6.15。2026-07-29 加入，08-12 随「Bump FlashInfer to 0.6.17 and remove Kimi K3 workarounds」删除，活了 14 天。能删应是因为 0.6.17 已包含需要的改动（按升级与删除同在一个提交推断）；这份 diff 只对 0.6.15 有效，所以补丁在的时候 FlashInfer 的版本被钉死。
   </details>

6. FlashInfer 0.7.6.post1 发布于 12-03，#9949 在 11-26 就进了 main，0.7.6.post1 里有没有它？怎么查？

   <details markdown="1"><summary>答案</summary>
   没有。0.7.6 的发布分支在 11-20 从 main 分出，之后只挑了一部分提交过去，#9949 不在其中。发版日期晚于提交日期，说明不了包含关系。在 FlashInfer 的完整克隆里跑 `git merge-base --is-ancestor e4e029deb v0.7.6.post1`，退出码 1 表示不含；挑选过去的提交哈希会变，还要在 `git log v0.7.6.post1` 里按 PR 号搜一遍。
   </details>

7. torchtitan 在 2025-03-19 改用 `nn.RMSNorm` 时，提交说明记录的吞吐变化是多少？这个差距后来怎样补回来？

   <details markdown="1"><summary>答案</summary>
   Llama 8B 上每秒 token 数从 5233 降到 5173，约 1.1%。当时的 `nn.RMSNorm` 是原语组合；2025-07-18 PyTorch 合入 CUDA 融合 kernel `_fused_rms_norm`（v2.9.0），`rms_norm` 在输入不是 channels-last、不是复数、权重与输入数据类型一致时转给它。torchtitan 不用改代码就拿到了融合 kernel。
   </details>

8. 2026-02-15 vLLM 发现融合 all-reduce 在 DeepSeek V3 NVFP4 上出错。引擎这一侧怎样止血，又怎样恢复？止血依赖什么前提？

   <details markdown="1"><summary>答案</summary>
   止血：`DeepseekV3ForCausalLM.verify_and_update_config` 在模型是 NVFP4 量化、用户没有显式设置时把 `fuse_allreduce_rms` 设成 False，用户显式打开则只打警告。恢复：02-20 把 `flashinfer-python` 从 0.6.3 升到 0.6.4，删掉这段代码，重新默认打开。前提是 vLLM 一直保留着不融合的路径：关掉 pass，图里回到 all-reduce 加 RMSNorm 两步，仍能运行。
   </details>

9. 把 vLLM 的单元测试里那行 `assert all_reduce_fusion_pass.matched_count == 4` 删掉，只留 `assert_close(..., atol=1e-2, rtol=1e-2)`，会漏掉什么样的错误？第二章那组数的第一个输出是 bf16 的 1.3984375，融合路径的结果要差几格 bf16 才会让 `assert_close` 失败？

   <details markdown="1"><summary>答案</summary>
   会漏掉「新实现根本没被用上」：如果 pattern 因为重构一处也匹配不上，编译后的图和不编译一样，两边输出逐位相同，`assert_close` 必然通过，测试是绿的，FlashInfer 的 kernel 却一次也没被调用。所以要同时数替换次数（单测 4 处，端到端 Llama 3 8B 是 `2 × 层数 + 1`，32 层 65 处）。容差上限是 $$0.01 + 0.01 \times 1.3984 = 0.02398$$，bf16 在 1 到 2 之间一格是 $$2^{-7} = 0.0078125$$，差 3 格（1.421875）通过，差 4 格（1.4296875）失败。
   </details>

10. 一位用户在两卡 H100 上用 vLLM v0.35.0、手动装的旧版 FlashInfer 跑 Llama 3 8B，吞吐比同事的机器低，日志没有报错。按本文的定位顺序，先查什么、看哪几行日志、怎么修？

   <details markdown="1"><summary>答案</summary>
   先确认新实现有没有被用上：用 `VLLM_LOGGING_LEVEL=DEBUG` 启动，找 `Replaced N patterns`，和 65 比；再看有没有 warning「Flashinfer is not installed or comm module not found, skipping allreduce fusion pass」（旧版 FlashInfer 没有 `allreduce_fusion` / `create_allreduce_fusion_workspace`，导入探测失败，pass 静默停用），以及工作区的「Initialized FlashInfer Allreduce norm fusion workspace with backend=…」或「Failed to initialize …」。然后 `pip show flashinfer-python`，对 vLLM `requirements/cuda.txt` 钉的 `0.7.6.post1`。修法是装回钉的版本；装不回又在默认的 `mnnvl` 后端上遇到录图卡住，可以设 `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`，或用 `-cc.pass_config.fuse_allreduce_rms=False` 关掉融合。
   </details>

[《系列总结与通关自测》中的 RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-consumers)把这个迁移缩到两个消费方：分别接入，共用一套契约测试，在支持矩阵里签字，再按同一份记录切默认或回滚。

## 十、附录：两个引擎接入融合 all-reduce 的完整对照

| | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|
| 在哪里调用 | 编译 pass `AllReduceFusionPass` 把图里的 all-reduce + RMSNorm 换成自定义算子 | 模型层：`layernorm.py` 的 RMSNorm 里直接调 `flashinfer_allreduce_residual_rmsnorm` |
| 什么时候打开 | `-O2`、TP > 1、CUDA、capability 9.0 或 10.x、装了 FlashInfer | 名单里的 22 个架构和 Mistral Large 4 在 SM100、TP > 1 时自动设为 `auto`（还要求没开 attention DP、`moe_a2a_backend` 为 `none`）；MiMo V2 在 SM100 上自动设为 `cutedsl`；SM90 上的全部模型、其他模型（含 Llama）由用户传 `--flashinfer-allreduce-fusion-backend`。`--enforce-disable-flashinfer-allreduce-fusion` 强制关 |
| 用哪个后端 | `auto`：单机先 `mnnvl`，建不起来退 `trtllm`；多机只在 Blackwell 上用 `mnnvl` | `auto`：SM90 单机 `trtllm`，SM100 `mnnvl` |
| 怎样确认 FlashInfer 有这个接口 | `hasattr` 检查 `allreduce_fusion` 与 `create_allreduce_fusion_workspace` | 同样检查两个函数，再用 `inspect.signature` 看有没有 `group`、`comm_backend`、`trigger_completion_at_end` 三个参数 |
| 大小上限 | 按 capability 与 TP 分表（H100、TP=2 为 64 MiB，Llama 3 8B 即 8192 个 token） | 按 `max_token_num` 创建工作区；本步超过 2048 个 token（`FUSE_ALLREDUCE_MAX_BATCH_SIZE`）不融合 |
| 输出写到哪里 | 原地：`norm_out=None` 时写回 `allreduce_in`，残差写回 `residual` | 新分配：`torch.empty_like` 出 `norm_out`、`residual_out` |
| 累加精度 `fp32_acc` | `True`（`FlashInferFusedAllReduceParams`）；只对 `trtllm` 后端生效，`mnnvl` 总用 fp32 | 也是 `True`：函数参数的默认值，RMSNorm 调用处不传 |
| one-shot / two-shot | `trtllm` 后端按 vLLM 自己的表 `_FI_ALLREDUCE_ONE_SHOT_MAX_SIZES_MB` 选（H100 两卡 32 MiB 以内 one-shot），`mnnvl` 后端交给 FlashInfer | `use_oneshot=None`，交给 FlashInfer 选 |
| 条件不满足时 | 编译时：那个区间的图不替换 | 调用时：返回 `(None, None)`，调用方走不融合的路 |
| 为库的问题写的绕行 | `trtllm` 后端走 one-shot 时把 `trigger_completion_at_end` 设为真，避免下一个 kernel 读到未写完的缓冲区出 NaN（注释指向 flashinfer#1223） | 子类 `_FixedTorchDistBackend` 修正 FlashInfer 的 `TorchDistBackend`：广播时把组内 rank 当成全局 rank 传 |

Table: 两个引擎接入 FlashInfer 融合 all-reduce 的代码对照

[^q0]: 下沉的条件有四条：复用面大（不止一个引擎要它，如融合 all-reduce + RMSNorm 被 TensorRT-LLM、SGLang、vLLM 使用）；接口能不带引擎私有状态（PagedAttention 的读路径用块表作显式参数，融合 all-reduce 只在创建工作区时传一次进程组）；引擎不再需要频繁改它；库团队能承担 kernel 的回归，引擎保留开关与回退。下沉分三步：库里有了、引擎切过去并保留回退、引擎删掉自己的，到第三步维护负担才真正转移，PagedAttention 从库支持块表到 2026-07-02 删除隔了两年多。引擎把外部实现拿回来的理由是：要上游没有的改动（vLLM FlashAttention 分支的 `cp_world_size`、`s_aux`）、要上游正式版里没有的移植（DeepGEMM）、要按自己的节奏改和回滚、要统一交付方式（stable ABI、包名）；拿回的程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎。详见[第三章](#三下沉引擎的算子进入领域库)、[第四章](#四上浮引擎把外部实现拿回来维护)、[第七章](#七下沉与上浮的判据和代价)。
[^q1]: FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（DCP 用的 `cp_world_size` 等、attention sink 的 `s_aux`、选 FA2 / FA3 / FA4 的 `fa_version`）、自己的 CMake 构建与安装到 `vllm/vllm_flash_attn` 的包名、PyTorch stable ABI 绑定；v0.35.0 之前一年改了 35 次钉的提交，其中 3 次回滚，分支让它按自己的节奏发版和回滚，代价是与上游同步（最近一次压缩同步 +33942 / −7102 行，分支独有 106 个非合并提交）。DeepGEMM 一开始 vLLM 不改 kernel，钉上游 `nv_dev` 分支上的提交就够，代价是按 Python 版本各构建一份、留在 ABI 白名单上、维护兼容层，这些都忍得住；到 2026-09 上游的 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植，留在原处升不了级、升上去丢功能，vLLM 才在 09-15 改钉自己的分支（正式版加五个提交），10-06 又在分支里把绑定换成一份 abi3。SGLang 更早就维护了换成 TVM FFI 绑定的 `sgl-project/DeepGEMM`。详见[第四章](#四上浮引擎把外部实现拿回来维护)。
[^q2]: 它最早是 NVIDIA 推理引擎 TensorRT-LLM 的内部 kernel；2025-06-18 FlashInfer 合入 #1131 把它移植进来，06-30 随 v0.2.7 发布，07-14 去掉只能在 SM100 上构建的限制。SGLang 于 2025-07-02 在模型层接入，vLLM 于 07-11 以编译 pass 接入，第一版在算子内部按消息大小判断，超过 1 MiB 退回自己的 all-reduce 加 `_C.fused_add_rms_norm`。之后 vLLM 在 2025-11-10 按 compute capability 分表给出上限（H100、TP=2 为 64 MiB），2026-02-09 改用 FlashInfer v0.6.0 的统一接口 `allreduce_fusion`，02-11 在 `-O2`、TP > 1、装了 FlashInfer 时默认打开，从接入到默认用了 215 天。v0.35.0 钉 `flashinfer-python==0.7.6.post1`，回退改由编译区间承担。详见[第二章](#二融合-all-reduce--rmsnorm-从引擎走进-flashinfer)。
[^q3]: 到引擎删掉自己那一份的时候。下沉分三步：领域库实现并发布同一个契约；引擎接入库的实现，自己的留作回退，基准站住后默认打开；回退路径长期没人走了，引擎删掉自己的 kernel、测试和基准。只走到第一步是复制：vLLM 的 custom all-reduce 被改编进 SGLang 和 FlashInfer，但两个引擎都不用 FlashInfer 那一份，维护负担反而多了；后来 vLLM 用工作区式的 `allreduce_fusion` 顶替它的一部分（H100 两卡全部、四卡 2 MiB 以内），这才是第二步。PagedAttention 走完了三步，2026-07-02 删除 1472 行；ROCm 的一份因为没有替代还在，第三步要等每个平台都有替代。详见[第三章](#三下沉引擎的算子进入领域库)。
[^q4]: kernel 是同一个 `flashinfer.comm.allreduce_fusion`，但两边不同：vLLM 在编译 pass 里替换图，SGLang 在模型层直接调用；H100 单机上 vLLM 先试 `mnnvl` 后端、SGLang 用 `trtllm`，one-shot 与 two-shot 的门槛也不同；vLLM 用 `hasattr` 探测接口，SGLang 还用 `inspect.signature` 看三个可选参数；vLLM 为 flashinfer#1223 在 one-shot 时强制 `trigger_completion_at_end`，SGLang 用 `_FixedTorchDistBackend` 修正 FlashInfer 广播时把组内 rank 当全局 rank 的问题。默认值也不同：H100 多卡上 vLLM 默认打开，SGLang v1.0.1 只在 Blackwell 上自动打开。版本上，SGLang 钉的 0.7.7 在相关文件上比 vLLM 钉的 0.7.6.post1 多一个提交：清零偏移改用 64 位计算（#9949），每份缓冲区达到 1 GiB 时，没有它会静默给出错的和。两个引擎装不进同一个环境，各自等待、各自升级，2026 年里两边升 FlashInfer 都发生过回滚。详见[第五章](#五跨引擎复用同一个库两种钉法)。
[^q5]: 先切过去，等框架的实现站住后删掉自己的，契约由框架的公开接口承担。torchtitan 在 2025-02-06 删掉自己的 Triton `fused_rmsnorm`（369 行），03-19 改用 `nn.RMSNorm`，提交说明记录 Llama 8B 吞吐从每秒 5233 降到 5173 个 token（约 1.1%），04-17 删掉 `norm.py` 与 `norm_type` 配置；2025-07-18 PyTorch 合入 `_fused_rms_norm`（v2.9.0），`rms_norm` 的签名不变，对 channels-last、复数、权重与输入数据类型不同的输入退回原语组合，torchtitan 不改代码就拿到融合 kernel。PyTorch 自己对 FlashAttention 也从复制进 ATen（2022-09-09）改成钉上游的子模块（2025-02-26，删除 5749 行）。详见[第六章](#六下沉到框架pytorch-吸收的算子)。
[^q6]: 由两边分担：库团队修 kernel 并发版，引擎团队负责发现、按条件关掉默认值、改钉版本、再打开。vLLM 在 2026-02-11 默认打开融合 all-reduce，02-15 发现它在 DeepSeek V3 NVFP4 上出错，在 `DeepseekV3ForCausalLM.verify_and_update_config` 里对用户未显式设置的情况关掉默认、对显式打开的只打警告；02-20 升 `flashinfer-python` 0.6.3 → 0.6.4 后删掉这段代码、重新打开。能这样止血，前提是引擎留着不融合的路径；这也是下沉之后迟迟不删引擎自己实现的一个理由。详见[第七章第 3 节](#3-三种代价)。






