---
layout: post
title: 算子工程：从一个 kernel 到算子库生态（总纲）
subtitle: "Operator Engineering: From One Kernel to an Operator Library Ecosystem"
date: 2026-09-01 22:00:00
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, Megatron-LM, FlashInfer, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2027-01-02**：本系列的源码引用基于 vLLM v0.35.0、SGLang v1.0.1、FlashInfer 0.7.6.post1，训练侧是 torchtitan v0.5.0、Megatron-LM core_v0.21.0、TE v2.22.0；讲迁移、弃用、升级的例子保留事件当时的版本。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

## 内容简介

**动手入口**：先做[《扩展 PyTorch（上）——C++ 扩展与自定义算子》中的 Python 实现](/extending-pytorch-cpp-extensions-and-custom-operators.html#三阶段一python-实现)，把一个算子注册并跑起来；再做[《系列总结与通关自测》中的 RMSNorm 任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)，在 CPU 上验收两个实现怎样共存、迁移和回滚。真实性能另在目标卡上验收，跨库与跨硬件的例子以推理为主。

《算子工程：从一个 kernel 到算子库生态》是一组系列文章，面向**负责训练框架或推理引擎的架构师**，以及带算子团队的技术负责人。它排在 [AI-Infra 学习地图](/ai-infra-learning-roadmap.html)引擎层的最后，系统讲解一个框架里的算子从哪里来、由谁维护、怎样共存、怎样保持正确和快，以及算子库之间怎样协作和演进。

它回答的问题是：

> **vLLM v0.35.0 里，同一个 RMSNorm 在 H100 上有三种跑法：编译器生成的、vLLM 手写的、和 all-reduce 一起融进 FlashInfer 的，用哪个由编译开关和卡数决定；4 bit 权重的线性层在 CUDA 上按性能排了 7 个候选；`fused_moe/configs/` 下躺着 369 个按 GPU 型号调好的 JSON；它依赖的 FlashInfer 钉在 0.7.6.post1，两周后发布的 SGLang v1.0.1 钉的却是 0.7.7。训练那边，Megatron-LM 的优化器在 Transformer Engine、Apex、PyTorch 三个库之间回退。这样一层东西应该怎样分层、谁来决定一个算子放在哪个库、怎样保证换了实现结果还对、性能不退、包还能装上？[^q0]**

地图上已有的系列把算子当作单个对象讲过一遍：怎样定义和注册一个算子、怎样写一个快的 kernel、怎样把它接进 vLLM。其中[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)专讲单个算子：一个算子怎么实现、怎么接进引擎、同一个算子的多个实现怎么选、上线后怎么排障。它是本系列的前置，本系列直接使用它建立的词汇：契约、参考实现、容忍度、回退，以及两组名字：kernel 从哪来的三条实现路线（原语组合、直接手写、调外部库），把相邻几步合进一个 kernel 的三种融合办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。

那些系列回答了「一个算子怎么做出来」。这个系列回答「**几百个算子作为一个整体怎么组织、怎么管**」：

| 已有系列讲到哪里 | 本系列打开什么 |
|---|---|
| 《算子开发》：一个算子要交出契约、实现、选择、与编译器的接口、测试、交付六样东西，多个实现由有序的候选和能力声明来选 | 一步推理、一步训练里的每个算子来自哪个库；几百个算子分属哪几层、各层由谁维护、按什么节奏发版 |
| 《PyTorch 深度实践》：一个自定义算子要定义 schema、注册到 DispatchKey、写 Meta 实现 | 这个算子该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商，用六条判据逐条判定 |
| 《GPU Kernel 工程》：怎样写一个 RMSNorm kernel、用多大的容忍度测它 | 容忍度为什么要按数据类型统一成一张表，RMSNorm 为什么在 float16 上单独放宽到 atol 1e-2 |
| 《大模型推理系统揭秘》：vLLM 有平台抽象和可选的 attention 后端 | 接入一块新的加速卡时，哪些工作落在平台插件里，哪些绝不该碰框架核心；覆盖矩阵里的缺口怎样回退 |
| 《大规模训练工程》：激活重计算能省显存 | 一个训练算子要声明自己保存哪些张量、以什么格式保存：Megatron 可以把 SwiGLU 的输入以 FP8 保存，一层省下 224 MiB |
| 《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)：评判一个选择层的四个条件，不给架构设计 | 照这些条件从零组织一个覆盖全部算子的算子层，该统一什么、该分开什么；这一部分是主张，不是源码事实 |
| 《RL 后训练基础设施》：训练器和推理引擎算出的 logprob 本来就不同 | 这个差落在哪些算子上，vLLM 的批不变模式怎样把线性层换成固定规约顺序的 Triton matmul、在 Hopper 上关掉 cuBLAS 的 split-K 来消除它 |

表：已有系列讲到的地方与本系列打开的地方

系列的组织原则来自算子作用范围的大小：**先是一类负载里的一组算子，再是一个框架里的全部算子，最后是多个框架、多家硬件共享的算子库**。正文分四部分：两类负载各有哪些算子、放在哪归谁、怎样一直管住、换一种硬件会怎样，后一部分用前一部分建立的事实。最后一篇是设计讨论：从前面核实过的现状出发提出主张，并写明主张的弱点。

全系列反复回到两组具体场景作为锚点，每一部分都在它们上面验证结论。

### 锚点：一步训练与一步推理

训练侧以 PyTorch 原生的写法为主线（torchtitan v0.5.0，Llama 3 8B 的默认配置），再换成 Megatron-LM core_v0.21.0 加 Transformer Engine（TE）v2.22.0，看哪几行变了。推理侧是 vLLM v0.35.0 在 Hopper 上用 bf16 服务一个 Llama 类 dense 模型，分 prefill 与 decode 两种形状。

各篇的数都按同一个模型算：Llama 3 8B，hidden 4096、32 层、RMSNorm 的 eps 1e-5，一步推理调用 65 次 RMSNorm；手算用同一行玩具输入 `x = [1, 2, 3, 4]`。一步 decode 有几个请求随篇而定，形状要看清楚：《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)用 4 个请求，单看一次调用的形状 `[4, 4096]`；本系列的[《推理侧算子》](/inference-side-operators.html)等讲带宽和 kernel 选择的篇用 64 个请求，那里的算术强度、字节数都按 64 算。

| 计算 | PyTorch 原生：torchtitan v0.5.0 | Megatron-LM + TE v2.22.0 |
|---|---|---|
| 归一化 | `nn.RMSNorm` → ATen 的 `_fused_rms_norm` CUDA kernel；前向多返回一个 `rstd` 留给反向 `_fused_rms_norm_backward` | 两处 RMSNorm 分别并进后面的 QKV 投影与 MLP 第一个线性层，都是 TE 的 `TELayerNormColumnParallelLinear` |
| 投影 | `nn.Linear` → cuBLAS | TE 内部的 GEMM，走 cuBLASLt |
| attention | 默认 `varlen`：PyTorch 的 `varlen_attn` 先试 cuDNN（Hopper 及以后），不满足条件用 FlashAttention；可改用 FlexAttention（`flex`、`flex_flash`）；语言模型不支持 SDPA | TE 的 `TEDotProductAttention` 在 FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现三个后端之间选 |
| MLP 激活 | `F.silu(gate) * up`：默认编译这一段，由 Inductor 融合 | Megatron 自己的融合算子（Llama 无 bias，入口是 `bias_swiglu_impl`）：装了 Triton 走 `TritonSwiGLUFunction`，前向、反向各一个手写 kernel；否则退回由 `torch.compile` 融合的 `SwiGLUFunction` |
| 损失 | `F.cross_entropy`（ATen） | Megatron 自己的 `fused_vocab_parallel_cross_entropy` |
| 优化器 | PyTorch 的 `AdamW`，默认用 `fused` 实现 | 依次尝试 TE 的 `FusedAdam`、Apex 的 `FusedAdam`、PyTorch 的 `AdamW`（最后一级没传 `fused`，用默认的 foreach 实现） |
| 通信 | FSDP2 / DTensor 经 `torch.distributed` 调 NCCL | 经 `torch.distributed` 调 NCCL |
| CUDA Graph | 默认打开（`disable_accelerator_graphs = False`）：把一次参数更新的全部 micro-batch 的前向 + 反向录成一张图，形状不许变 | 默认不用 |

表：一步训练的算子来源：PyTorch 原生与 Megatron-LM + TE

| 计算 | prefill（一批 prompt，每个请求几百到几千个 token） | decode（每个请求一个新 token） |
|---|---|---|
| 投影 | `F.linear` → cuBLAS；行数 M 是本步全部 prompt token 数，算力受限 | 同一个 `F.linear` → cuBLAS；M 只是本步的请求数，带宽受限 |
| 归一化、激活 | 开编译（默认 `-O2`）时由 Inductor 生成的 Triton kernel，TP > 1 时 all-reduce 之后的加残差与 RMSNorm 并进下面那个 FlashInfer kernel；不开编译时调用 vLLM 自己的 CUDA kernel | 同左 |
| KV 写入 | vLLM 自己的 `reshape_and_cache_flash`：写入整个 prompt 的 K、V | 同一个 kernel：每个请求只写一个 token |
| attention | 同一次 `flash_attn_varlen_func` 调用（带 block table 读分页 KV），Q 长；Hopper 上来自 vLLM 维护的 FlashAttention 分支，Blackwell 上优先 FlashInfer | 同左，每个请求的 Q 长度为 1 |
| 张量并行 all-reduce | 开编译、TP > 1、装了 FlashInfer 时，与加残差、RMSNorm 一起融成 FlashInfer 的 `allreduce_fusion`（H100 两卡上限 64 MiB，即 8192 个 token）；不开编译时由 FlashInfer 单独的 all-reduce 接，两卡上限也是 64 MiB；四卡时这个上限只有 2 MiB，64 MiB 的消息走 NCCL | 开编译时同一个融合 kernel；不开编译时消息只有 512 KiB，两卡、四卡都走 FlashInfer 单独的 all-reduce |
| logits 与采样 | 只对每个请求的最后一个 token 算 logits，张量并行时按词表切分再 all-gather；采样在这一批有 top-k / top-p、没有贪心请求、没有显式 seed、不返回处理后的 logprobs 时用 FlashInfer 的 kernel，否则用 vLLM 的 Triton kernel | 每个请求一行 logits；采样同左 |
| CUDA Graph | 含 prefill 的 batch 在 512 个 token 以内分段捕获，KV 写入与 attention 留在图外；超过 512（`max_cudagraph_capture_size` 的默认上限）不用图 | 纯 decode 的 batch 捕获整图 |

表：一步推理的算子来源：prefill 与 decode（vLLM v0.35.0，H100）

**说明**：

1. **两种训练做法是两种分层策略**：PyTorch 原生几乎全部用框架与编译器这一层的算子（ATen、`varlen_attn`、Inductor、PyTorch 自带的融合优化器）；Megatron-LM 把归一化、投影、attention、优化器交给 TE 这个独立的领域库，再加上自己的融合算子。
2. **prefill 与 decode 用的库几乎一样，差在形状**：vLLM v1 把两者放进同一个 batch、同一次 attention 调用里算；差的是 GEMM 的 M、attention 的 Q 长度、all-reduce 的消息大小，以及由形状决定的选择（融不融进 FlashInfer、custom all-reduce 还是对称内存或 NCCL，整图、分段还是不用 CUDA Graph）。
3. **每一处都有「同一个计算、多个来源、运行时选择」**：torchtitan 按配置在 varlen 与 FlexAttention 之间选，varlen 内部再在 cuDNN 与 FlashAttention 之间选，TE 在三个 attention 后端之间选，vLLM 按 GPU 型号选 attention 后端、按编译开关、卡数和消息大小选 all-reduce、按编译开关选归一化的实现，Megatron 的优化器按安装情况三级回退。单个算子上怎样选，《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)讲过；几百个算子都这样时归属、正确、性能、交付怎样管，是第二、三部分的起点。

源码阅读的主对象是 vLLM v0.35.0。选它不是因为它唯一，而是因为它把「同一个算子多个实现」这件事做得最显式：`CustomOp` 的平台分支、低比特线性层的候选表、融合 pass、外部项目的构建方式都在一个仓库里，可以逐行读到。训练侧以 torchtitan 为主，是因为它的每一步都落在 PyTorch 自带的算子上，最容易看清训练比推理多出什么；Megatron-LM + TE 单独一章，是因为它代表另一种分层策略：把算子交给领域库、自己写融合。SGLang v1.0.1 和 FlashInfer 0.7.6.post1 作为对照出现在讲依赖与生态的几篇里。


## 缩写

{% include glossary-table.html series="operator-engineering" %}


## 为什么写这个系列？

### 前面的系列讲到单个算子为止

地图上和算子有关的内容已经很多，但都停在「一个算子」或「一个框架」的粒度上：怎样定义和注册一个算子、怎样写一个快的 kernel、怎样把它接进 vLLM，以及《算子开发》讲的一个算子从需求到交付、多个实现怎样选。这些系列合起来给出了所有机制，但有三处只能给结论、给不出体系：

1. **一个算子放在哪一层、归谁**。[《测试与 benchmark——证明一个 kernel 又对又快》](/testing-and-benchmarking-a-kernel.html)讲了一个 kernel 怎样注册成 PyTorch 算子、怎样证明它又对又快，[《大模型推理系统揭秘（15）：硬件形态的扩展：Platform 与硬件插件》](/hardware-shapes-platform-and-plugins.html)讲了 Platform 与 Attention Backend 的选择，《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)讲了同一处的多个实现怎样选，但都没有讲一个新写的 kernel 该留在引擎里、贡献给独立的库，还是交给编译器，也没有讲各层由谁维护、团队之间的契约签在哪一层。
2. **正确与性能怎样持续地保证**。容忍度、确定性、批不变、调优配置、性能回归各在不同的系列里出现过一次，没有作为一个体系讲：谁定标准、谁签字、换了实现之后哪些缓存和 CUDA Graph 要失效。
3. **算子库之间的关系**。没有一篇讲过 FlashInfer、TE、DeepGEMM 这类独立算子库在生态里的位置，引擎什么时候该把外部实现 fork 回来，两个引擎依赖同一个库的不同版本意味着什么。

### 算子分散在很多个库里

只看 vLLM v0.35.0 一个仓库：

- 它从源码构建 8 个外部项目（`cmake/external_projects/`）：7 个钉在 vLLM 自己组织下的仓库（FlashAttention、FlashMLA、DeepGEMM 等的分支），1 个按 commit 直接钉上游（Triton 的 `triton_kernels`）；
- 它通过 pip 依赖 FlashInfer，`requirements/cuda.txt` 把版本钉在 0.7.6.post1；SGLang v1.0.1 钉的是 0.7.7，两个引擎依赖同一个库的不同版本；
- 它自己的 C++ / CUDA 算子注册在 `_C`、`_moe_C`、`_C_cache_ops`、`_C_custom_ar` 等多个命名空间里；
- 同一块卡上，一个算子常有好几个实现：4 bit 权重的线性层在 CUDA 上有 7 个候选（`CutlassW4A8`、`Machete`、`Marlin`、`Conch`、`Exllama`、`TritonW4A16`、`Humming`），各自只支持一部分（权重类型、激活类型、group size、有没有 zero point）组合，谁更快取决于形状和 GPU 型号；RMSNorm 有 PyTorch 原语写的参考实现、vLLM 的 CUDA kernel、NVIDIA 的 oink、AMD 的 AITER 四个来源，开不开编译默认用的不是同一个；
- `fused_moe/configs/` 下有 369 个 JSON 调优文件，每个对应一组（专家数、中间维度、GPU 型号、量化方式、块形状）。

训练框架里，一个算子在一个设备上通常只有一个实现：PyTorch 的 Dispatcher 按张量的 DispatchKey 查表，CUDA 张量就走 CUDA kernel，剩下的选择交给 cuBLAS 内部的启发式。**DispatchKey 只能回答「这是什么张量」，回答不了「这次用哪个实现最好」**，所以推理引擎在它上面又叠了一层按策略选择的机制，这一层设计得好不好，决定了换一块卡、加一种量化格式时要改多少代码。

训练侧的算子也不只来自 PyTorch：Megatron-LM core_v0.21.0 的 `megatron/core/fusions/` 下有 19 个融合算子文件，`megatron/core/` 里有 47 个文件导入 Transformer Engine（整个 `megatron/` 是 51 个），优化器在 TE、Apex、PyTorch 三个库之间回退。新模型、新硬件、新精度格式每来一次，变化都先落在这一层，而且同时落在好几个库里。

> [!NOTE] Java 经验参照：JDBC 驱动与依赖仲裁
>
> 后端工程师对「一份接口、多个实现、运行时挑一个」并不陌生。`java.sql.Driver` 是契约，各家数据库的驱动是实现，`DriverManager.getConnection` 按注册顺序逐个问驱动 `acceptsURL`，用第一个接受的——这和 vLLM 的 `choose_mp_linear_kernel` 按优先级逐个调用 `can_implement`、用第一个能做的，是同一个结构。依赖也一样：两个模块要同一个库的不同版本，Maven 要做依赖仲裁。
>
> 不成立的地方有两处。第一，JDBC 驱动之间没有「参考实现」和「容忍度」：一个驱动返回的结果要么对要么错，而两个 RMSNorm kernel 的输出本来就差几个 ulp，「对」要用一张按数据类型分档的容忍度表来定义。第二，Java 可以用 shading 把冲突的依赖改包名各带一份；Python 的原生扩展要这样做，得像 vLLM 对 FlashAttention 那样把源码编进自己的 wheel、改写导入路径。直接从 pip 装的依赖做不到：同一个环境里只能装一个版本的 FlashInfer，vLLM 和 SGLang 钉的版本不同，就不能装进同一个环境。

### 高阶问题需要一个独立的地方回答

架构评审和面试里常被问到的问题，都要横跨好几个机制系列才能回答：

1. 训练和推理的算子是不是分开的？有什么区别？
2. 算子库分几层？一个新算子该放进引擎、独立的算子库、编译器，还是硬件厂商的库？
3. 新硬件进来，适配工作落在哪一层？
4. 外部 kernel 库引进来之后，版本和性能回归由谁负责？
5. 推理结果和训练结果对不上，是 bug 还是可以接受的误差？

每个问题的答案都是「看情况」，本系列要做的是把「看什么情况」讲成可以检查的判据。

**一个算子放在哪个库，比它怎么写更难决定。** 一步 decode 里的算子来自五处：cuBLAS、vLLM 维护的 FlashAttention 分支、FlashInfer、vLLM 自己的 kernel、Inductor 生成的 Triton kernel。一个新写的融合 kernel 是留在引擎里、贡献给 FlashInfer，还是推给硬件厂商，或者干脆不写、用原语交给编译器融合，决定了它被多少个框架复用、多久能随版本发出去、出了问题谁来修。这类决定没有现成的判据，各家框架的做法是在一次次事故和重构里形成的。本系列用六条判据来回答它：与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属。

**训练和推理的算子，契约统一、实现分离。** 同一个 SwiGLU，Megatron-LM 写成一个 `torch.autograd.Function`（Llama 无 bias，装了 Triton 时用的是 `TritonSwiGLUFunction`）：前向把输入存进 `ctx.save_for_backward`（可以先转成 FP8 再存），前向和反向各是一个手写的 Triton kernel。vLLM 写成 `silu_and_mul(Tensor! result, Tensor input) -> ()`：输出由调用者预先分配，没有反向，不保存任何东西。这两处不同来自第一个根源：**要不要反向**。第二个根源是**行数 M 多大、每步变不变**：GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。训练一个 micro-batch 有 8192 个 token，`gate_up` 投影是 2493，远高于 H100 的拐点 295，在算力屋顶上；decode 一步只有几十个请求，batch 64 时约 63，远低于 295，在带宽屋顶下。prefill 说明这是两个根源：它的 M 和训练一样大，却没有反向。要说清分离在哪几处、各由哪个根源推出，需要把两类负载各自讲透再对照。

[「最终目标」](#最终目标)一节列出了读完后能回答的问题与对应的篇目。

### 现有材料的断层

现有的几类材料各缺一块：

- **论文**讲单个 kernel 的算法（FlashAttention、Marlin、FlashInfer 的论文），不讲它进了框架之后怎样和其他实现共存；
- **框架文档**讲怎样注册一个自定义算子（`torch.library`、vLLM 的贡献指南），不讲这个算子该放进哪个仓库、由谁维护；
- **博客与教程**讲怎样写一个快的 CUDA / Triton kernel，止步于单个 kernel 的性能；
- **一线经验**散落在 PR 描述、issue 和源码注释里：vLLM 的 `TODO(luka/TJ) use aiter, vllm_c, native by default on ROCm`、`CustomOp.maybe_compile` 里「不透明的自定义算子仍应尽可能拆开」的提醒，说的都是算子层的架构问题，但没有人把它们整理成判据。

本系列想填补的是从「能写一个快的 kernel、能把它注册进框架」到「能为一个训练或推理框架设计算子层，并在评审里回答算子该放哪、归谁、怎样保证正确与性能」之间的那段路。


## 适合哪些读者？

### 负责推理引擎、被多实现和多版本困扰的架构师

你的引擎里一个算子有好几个实现，选择逻辑散落在模型文件、环境变量和 kernel 的 launch 函数里；有人问「线上这个请求到底跑了哪个 attention kernel」，要翻三个地方才答得上来；升级一次 FlashInfer 要排查一周。选择逻辑怎样收拢、线上跑了哪个实现怎样查，先读《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)和[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)；本系列的[《推理侧算子》](#1-推理侧算子)给出一步 decode 的逐算子来源，第二、三部分讲这些实现的归属、正确、性能与升级，是为你准备的；[《一个理想的算子选择层》](#12-一个理想的算子选择层)讨论这些散落的选择机制里哪些差异有理由、哪些该做成一套。

### 负责训练框架、在原生 PyTorch 与领域库之间做选择的架构师

你在决定新框架用 PyTorch 原生组件（像 torchtitan）还是依赖 TE 这样的领域库（像 Megatron-LM），要不要自己写融合算子，FP8 训练用谁的配方；或者 RL 团队报告训练器和 rollout 算出的 logprob 对不上，问你是不是 bug。重点读[《训练侧算子》](#2-训练侧算子)、[《训练算子与推理算子的对比》](#3-训练算子与推理算子的对比)和[《数值契约与训推一致》](#7-数值契约与训推一致)；反向、融合优化器、FP8 状态各自怎样写，在《算子开发》的[《带反向的算子》](/operators-with-backward.html)与[《融合优化器》](/fused-optimizer-operators.html)里。

### 带算子团队的技术负责人

你的团队写了一个比现有实现快 30% 的融合 kernel，要决定把它留在引擎里还是贡献给独立库；框架团队要你承诺性能，你要决定这个承诺写在哪一层、用什么基准验收；团队想再引入一种 kernel 语言。重点读[《算子库的分层与归属》](#4-算子库的分层与归属)、[《算子的放置判据》](#5-算子的放置判据)和[《算子的准入与生命周期》](#10-算子的准入与生命周期)；kernel 技术栈怎样取舍在《算子开发》的[《算子的实现路线》](/operator-implementation-routes.html)里。

### 把一块新硬件接进框架的工程师

你要把一块新加速卡接进 PyTorch 和 vLLM：算子覆盖要做到什么程度才能跑起一个模型，缺的算子怎样回退，哪些代码放进插件、哪些绝不能碰框架核心，硬件厂商自己的算子库覆盖到哪一层时框架该怎样对接。重点读第四部分，其中[《一个理想的算子选择层》](#12-一个理想的算子选择层)列了 v0.35.0 里树外插件面对的十三个入口和各自的缺口；一个实现怎样按平台接进 vLLM、缺的算子怎样回退，在《算子开发》的[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)和[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)里。


## 系列的整体主线

组织轴是**算子的作用范围从小到大**：先是一类负载里的一组算子，再是一个框架里的全部算子，最后是多个框架、多家硬件共享的算子库生态。单个算子本身由前置的《算子开发》系列讲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本系列主线：从两类负载到算子治理，再到生态
flowchart TB
    PRE["<b>前置：《算子开发》系列</b><br/>• 一个算子要交的六样：契约、实现、选择、与编译器的接口、测试、交付<br/>• 实现路线与融合办法<br/>• 多个实现的选择与回退、运行与排障"]
    subgraph P1["第一部分：两类负载——训练与推理各需要什么算子"]
        direction TB
        N01["<b>01《推理侧算子》</b><br/>• 一步 prefill 与 decode 有哪些算子、各从哪来<br/>• GEMM 的算术强度由 M 决定<br/>• 五类契约：前四类训练不需要，CUDA Graph 两边都用"]
        N02["<b>02《训练侧算子》</b><br/>• 以 PyTorch 原生的一步训练为主线<br/>• 训练侧多出的都是状态：反向、保存的张量、重计算、优化器<br/>• 换成 Megatron-LM + TE，哪几行变了"]
        N03["<b>03《训练算子与推理算子的对比》</b><br/>• 契约统一、实现分离<br/>• 根源一：要不要反向<br/>• 根源二：M 多大、每步变不变"]
        N01 --> N03
        N02 --> N03
    end
    subgraph P2["第二部分：放在哪、归谁"]
        direction TB
        N04["<b>04《算子库的分层与归属》</b><br/>• 现在在哪一层：四层，各层的维护者与发版节奏<br/>• 团队之间的契约签在哪一层"]
        N05["<b>05《算子的放置判据》</b><br/>• 应该在哪一层：六条判据，状态耦合优先<br/>• 用七个真实算子逐个判定"]
        N06["<b>06《算子在库之间的流动》</b><br/>• 怎样从一层搬到另一层：下沉、上浮、跨引擎复用<br/>• 一次迁移的五步与三类坑"]
        N04 -- "知道现状，再问该放哪" --> N05
        N05 -- "判据的答案会随时间变" --> N06
    end
    subgraph P3["第三部分：怎样一直管住"]
        direction TB
        N07["<b>07《数值契约与训推一致》</b><br/>• 一直正确<br/>• 三种不一致：随 batch、随实现、随精度格式<br/>• 容忍度、批不变、一致性四级"]
        N08["<b>08《调优配置与性能回归》</b><br/>• 一直快<br/>• 调优配置怎样生成、怎样过期<br/>• 回归体系与性能门禁"]
        N09["<b>09《依赖、构建与交付》</b><br/>• 装得上<br/>• 三种接入方式、JIT 与 AOT<br/>• 和 Python、libtorch、CUDA 对齐"]
        N10["<b>10《算子的准入与生命周期》</b><br/>• 把前面的关口串成一个算子从进入到退出的全过程<br/>• 进默认要拿出什么证据，删除沿引用链倒着拆"]
        N07 --> N10
        N08 --> N10
        N09 --> N10
    end
    subgraph P4["第四部分：多种硬件与设计讨论"]
        direction TB
        N11["<b>11《多硬件生态的形态与兼容》</b><br/>• 换一块卡，每层由谁提供<br/>• 框架怎样同时兼容"]
        N12["<b>12《一个理想的算子选择层》</b><br/>• 设计主张：做决定的时间点不统一<br/>• 契约、选择协议、树外登记三项统一<br/>• 把一张候选表按主张改完，前后对照<br/>• 主张的弱点与落地第一步"]
        N11 -- "插件面对的入口各写各的，哪些该做成一套" --> N12
    end
    PRE -- "用这些词汇看推理" --> N01
    PRE -- "用这些词汇看训练" --> N02
    N03 -- "知道有哪些算子，再问放在哪" --> N04
    N06 -- "归属定了，三类保证分开管" --> N07
    N06 --> N08
    N06 --> N09
    N10 -- "从一种硬件到多种硬件" --> N11
    classDef pre fill:#f5f5f5,stroke:#616161,stroke-dasharray: 4 3;
    classDef two fill:#e3f2fd,stroke:#1565c0;
    classDef gov fill:#fff8e1,stroke:#f9a825;
    classDef keep fill:#fce4ec,stroke:#c2185b;
    classDef eco fill:#e8f5e9,stroke:#2e7d32;
    class PRE pre;
    class N01,N02,N03 two;
    class N04,N05,N06 gov;
    class N07,N08,N09,N10 keep;
    class N11,N12 eco;
```

**说明**：

1. **词汇来自前置系列**：契约、实现、注册、分发、参考语义、容忍度，三条实现路线（原语组合、直接手写、调外部库）与三种融合办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子），以及有序候选、能力声明与回退，都由《算子开发》建立。本系列每一篇都用这些词，不再重新定义。
2. **第一部分建立事实**：锚点场景里每个算子的真实来源与契约。推理与训练各一篇，再一篇对照，对照时两边的事实都已讲过。前两篇只讲一步里有哪些算子、各从哪来、多出哪几类要求，每一类怎样实现由《算子开发》对应的文章讲。
3. **第二部分是连着的三问**：一个算子现在在哪一层（《算子库的分层与归属》），应该在哪一层（《算子的放置判据》），怎样从一层搬到另一层（《算子在库之间的流动》）。
4. **第三部分讲放好之后怎样一直管住**：正确、性能、交付各一篇，因为它们由不同的人负责、按不同的节奏变化；最后《算子的准入与生命周期》把这些关口串成一个算子从进入到退出的全过程。
5. **第四部分换掉前面一直不变的前提**：前十篇几乎都在一块 H100 上，《多硬件生态的形态与兼容》看换一种硬件会怎样。最后一篇《一个理想的算子选择层》从这些现状往下走一步，讨论从零组织一个算子层时该统一什么、该分开什么；它把一张真实的候选表按主张改了一遍，再列主张的弱点和落地第一步；这一篇是设计主张，和前面各篇的源码事实分开读。

| 部分 | 篇 | 这一部分回答什么 |
|---|---|---|
| 一、两类负载 | 01 推理侧算子<br/>02 训练侧算子<br/>03 训练算子与推理算子的对比 | 推理与训练分别需要哪些算子、来自哪些库、各有什么特有的契约；两者共享什么、在哪里分叉 |
| 二、放在哪、归谁 | 04 算子库的分层与归属<br/>05 算子的放置判据<br/>06 算子在库之间的流动 | 每个算子现在在哪一层、应该在哪一层、怎样从一层搬到另一层 |
| 三、怎样一直管住 | 07 数值契约与训推一致<br/>08 调优配置与性能回归<br/>09 依赖、构建与交付<br/>10 算子的准入与生命周期 | 怎样保证一直正确、一直快、装得上，怎样进入和退出 |
| 四、多种硬件与设计讨论 | 11 多硬件生态的形态与兼容<br/>12 一个理想的算子选择层 | 换一种硬件时每一层由谁提供；照这些现状，一个算子层该统一什么、该分开什么 |

表：正文各篇分属的四部分

贯穿全系列有三条线索：

| 线索 | 从《推理侧算子》到《一个理想的算子选择层》 |
|---|---|
| 锚点线 | 一步训练与一步推理的两张来源表，每篇在上面加一层：先看每个算子的契约，再看它属于哪一层库、为什么在那里、换实现时什么会失效，最后看换一家硬件时每一格由谁提供 |
| RMSNorm 线 | 同一个 RMSNorm：它的契约、登记在它名下的几个实现和开编译时默认走参考实现的原因，在《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)与[《算子的实现路线》](/operator-implementation-routes.html)里；本系列在《数值契约与训推一致》里看它在 float16 上单独放宽的容忍度，在《算子在库之间的流动》里看 torchtitan 怎样改用 `nn.RMSNorm` 拿到融合 kernel，在《多硬件生态的形态与兼容》里看它在五个平台上各由谁提供、一块新卡怎样换上自己的 kernel |
| 判据线 | 每一个决定（拆多细、放哪层、谁先谁后、承诺到哪一级一致性）由《算子开发》提出问题，在第一部分找到具体算子，在第二、三部分给出判据，在第四部分看换一种硬件是否还成立；《一个理想的算子选择层》回到「谁先谁后」这一类决定，把各处选择机制的差异分成必然的和偶然的 |

表：贯穿系列的三条线索


## 一步跑起来时，和算子有关的东西各活多久

除了「属于哪一层」，这个系列还有一条轴：**每一样东西活多久**。和算子有关的东西寿命差得很远：有的只活一步，有的跨步、跨迭代，有的落在磁盘上跨进程复用，有的写在仓库里跨版本。训练与推理的差别、治理要管的对象，都能在这张表上看到。

| 东西 | 谁产出它 | 存在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 保存给反向的张量（`save_for_backward` 的输入、RMSNorm 的 `rstd`） | 训练的前向 | 显存；Megatron 可以 FP8 保存、可以卸载到 CPU | 一步之内，从前向留到反向就作废 | 《训练侧算子》 |
| KV cache | 推理每一步的 `reshape_and_cache_flash` | 显存里的分页块 | 跨步，一个请求结束才释放 | 《推理侧算子》 |
| FP8 的 scale 与 amax 历史 | TE 的 delayed scaling | TE 模块的状态，经 `get_extra_state` 进 checkpoint | 跨迭代，随 checkpoint 跨任务 | 《训练侧算子》 |
| 优化器状态（Adam 的一阶、二阶矩） | 融合优化器 | 显存，可分片 | 整个训练，随 checkpoint 跨任务 | 《训练侧算子》 |
| 算子注册表（schema 与各分发键上的实现） | 导入扩展库时静态注册（`TORCH_LIBRARY`、`STABLE_TORCH_LIBRARY`） | 进程内的 Dispatcher | 进程 | 《算子开发》的[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html) |
| 选择结果（`CustomOp` 选中的 forward、低比特线性层选中的 kernel） | 层构造、模型加载 | 层对象的属性 | 进程；开编译时还被固化进编译产物 | 《算子开发》的[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)、[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| CUDA Graph | vLLM 启动时按 51 个 token 数各捕获一张；torchtitan 训练时把一次更新的前向 + 反向录成一张 | 显存 | 进程；kernel 与参数被录进图里，换实现要重新捕获 | 《推理侧算子》《训练算子与推理算子的对比》 |
| 编译产物（Inductor 生成的 kernel、vLLM 的编译缓存） | `torch.compile` 与 vLLM 的编译 pass | 磁盘；vLLM 的缓存键含各项配置、环境变量与 IR 算子每个实现源文件的哈希 | 跨进程，直到缓存键变化 | 《算子开发》的[《算子的实现路线》](/operator-implementation-routes.html) |
| JIT 编译的 kernel | FlashInfer 等库在首次调用时编译 | 磁盘（FlashInfer 默认在 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`，H100 上架构是 `90a`） | 跨进程，直到库版本或参数组合变化 | 《依赖、构建与交付》 |
| 二进制扩展库（vLLM 的 `_C_stable_libtorch` 等） | 构建 | wheel 包 | 一个发布版本 | 《依赖、构建与交付》 |
| 调优配置（vLLM `fused_moe/configs/` 下的 369 个 JSON） | 离线调优脚本 | 仓库文件 | 跨版本；文件里没有 kernel 的版本（94 个文件带的 `triton_version` 加载时被丢掉、不比较），kernel 改了，旧配置照样被加载，不报错也不告警 | 《调优配置与性能回归》 |
| 参考实现、容忍度、测试用例 | 算子作者 | 仓库 | 永久，算子的语义只写在这里 | 《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)、本系列的《数值契约与训推一致》 |

表：和算子有关的东西、存放位置与寿命

**结论**：

1. **训练与推理的状态在不同的时间尺度上**：训练算子要在一步之内把张量从前向留到反向，FP8 的 scale 还要跨迭代保留；推理算子不留任何东西给反向，但 KV cache 要跨步留到请求结束。前一半来自要不要反向，后一半来自推理逐个 token 生成、历史的 K、V 每步都要再读。
2. **选择结果会被固化**：开编译时，选中的实现被替换进计算图、写进编译缓存；捕获 CUDA Graph 时，kernel 和它的参数被录进图里。换实现或改优先级之后，缓存要能失效、图要重新捕获，否则改动不会生效。vLLM 把实现源文件的哈希算进缓存键，就是为了这件事。
3. **治理管的是活得比进程长的那几行**：JIT 缓存、二进制、调优配置、参考实现与测试跨版本存在，必须有人负责它们的生成、失效与升级。其中调优配置最危险：kernel 改了，旧配置不会报错，只会悄悄变慢。


## 章节结构与分章导读

### 1. 推理侧算子

以 vLLM v0.35.0 服务一个 Llama 3 8B 为对象，列出一步 prefill 与一步 decode 用到的全部算子和它们的来源，再看推理给这些算子加了哪些前向 kernel 本身没有的要求，其中哪些训练也有。每一类算子怎样实现、怎样接进引擎，由《算子开发》对应的文章讲，这一篇各节末尾给出链接。**推理算子比「一个前向 kernel」多出什么？**

这一篇会讨论：

- 一层 decoder 的算子序列与每个算子最终调用的 kernel，开编译与不开编译两条路径分开列；默认配置下一步推理的 kernel 来自五处：cuBLAS、Inductor 生成的 Triton kernel、vLLM 自己的 kernel、vLLM 维护的 FlashAttention 分支、FlashInfer；logits 只对每个请求的最后一个 token 计算；
- prefill 与 decode 用同一组调用，差在形状（同一次 `F.linear` 里，cuBLAS 可能按形状换 kernel），分三处看：
  - GEMM 的算术强度由行数 M 决定：以 `down_proj`（$$K = 14336$$，$$N = 4096$$，bf16）为例，M 从 8192 变成 64，算术强度从 2294 降到 62.7，从 H100 的拐点 295 之上掉到拐点之下；decode 一步读一遍 15.0 GB 权重至少 4.48 ms；
  - attention 是同一次 `flash_attn_varlen_func`，差在 Q 长度；新 token 的 K、V 按 `slot_mapping` 写入，历史 K、V 按 `block_table` 读取；decode attention 的算术强度是 4 FLOP/B，与 batch 大小无关，64 个请求、各 2048 个 token 上下文时一步读 KV 17.2 GB，比读权重还多；
  - 两卡张量并行时 all-reduce 的消息从 64 MiB 变成 512 KiB，五种实现按卡数和消息大小选：默认开编译时两步都融进 FlashInfer 的 `allreduce_fusion`，不开编译时两步都由 FlashInfer 单独的 all-reduce 接；四卡时它的上限降到 2 MiB，才会依次问到后面的 custom all-reduce、PyTorch 对称内存、NCCL；
- 推理特有的五类契约，每一类讲它是什么、为了什么、违反时的后果、训练要不要，并举一个例子：
  - 输出预分配、作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`）；
  - 跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）；
  - 低比特权重格式：显存里的权重格式属于选中的 kernel，`kernels/linear/` 下按格式分出 mixed precision、scaled mm、MXFP4、MXFP6、MXFP8、NVFP4 六个家族；
  - 采样：「对」按分布定义。FlashInfer 的 kernel 只保证统计上等价，所以有显式 seed 的请求让整批改用 vLLM 的 Triton kernel；
  - 能被 CUDA Graph 捕获：地址固定、补齐行无副作用、不做主机同步、通信缓冲区预先注册；
- 前四类训练都不需要；CUDA Graph 训练也用，同样要求地址固定、不做主机同步，推理多出来的是补齐和分段。

核心问题是：

> **一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？[^q1] 推理算子比前向 kernel 多出的五类契约，各是为了什么？[^q2]**

实践：这一篇没有配套脚本。读 `vllm/v1/attention/backends/flash_attn.py` 的 `forward`，找出 prefill 与 decode 共用的那次 `flash_attn_varlen_func`；读 `vllm/distributed/device_communicators/cuda_communicator.py` 的 `all_reduce` 与 `custom_all_reduce.py` 的 `should_custom_ar`，算一个 decode 步与一个 8K token prefill 的 all-reduce 消息各多大、各走哪个实现。

### 2. 训练侧算子

以 PyTorch 原生的写法（torchtitan v0.5.0）训练 Llama 3 8B 为主线：先用两个数把前向、反向、优化器走一遍，再逐项看训练比推理多出什么。第七章换成 Megatron-LM core_v0.21.0 加 TE v2.22.0，看哪几行变了、换来什么。每一类要求怎样实现，由《算子开发》的[《带反向的算子》](/operators-with-backward.html)与[《融合优化器》](/fused-optimizer-operators.html)讲。**训练算子比「一个前向 kernel」多出什么，换一种做法又会变什么？**

这一篇会讨论：

- 一步训练的三段（前向、反向、优化器）与梯度累加，一层里每个计算由谁提供：torchtitan 几乎全用 PyTorch 自带的算子（`_fused_rms_norm`、`varlen_attn`、编译器融合的 SwiGLU、fused AdamW），矩阵乘和通信落到 cuBLAS 与 NCCL；8 卡时每卡的模型状态约 16.1 GB，不随序列长度变，能动的是保存的激活；
- 训练侧多出的都是状态，按活多久排：
  - 反向：每个前向配一个反向和一份保存声明。PyTorch 的 `derivatives.yaml` 有 688 条求导规则，`_fused_rms_norm` 前向多返回一个 32 KiB 的 `rstd` 给反向用；
  - 为反向保存的张量：Llama 3 8B、seq 8192 时，SwiGLU 一段逐算子执行时一层 672 MiB，32 层 21 GiB；编译这一段后，前向和反向放进一张联合图，只存 448 MiB，32 层 14 GiB。峰值都在前向刚结束时。再往下省有三种办法：不存（重计算）、换位置（搬到 CPU）、换格式（FP8）；
  - 重计算：torchtitan 有四档，一层保存约 1088、736、288、64 MiB，多算的投影 GEMM 是 0、0、约 18%、约 33%，默认是第二档；被重算的一段要能重放，随机数状态要恢复；
  - 优化器状态：fused AdamW 每步每个参数读写 28 字节，foreach 是 80 字节；参数与两个矩用 float32 存，因为 bf16 会把一次 0.0003 的更新舍入掉；
- 换成 Megatron-LM + TE：两处 RMSNorm 并进后面的线性层，attention 交给 TE，SwiGLU 自己写反向和 Triton kernel、一层存 448 MiB（FP8 保存 224 MiB），重计算按模块切，随机数状态多存三份；优化器在 TE、Apex、PyTorch 之间回退，模型参数是 bf16、旁边另存一份 float32 副本，小更新在副本里攒够了 bf16 才动一格；用 TE 的 FP8 训练时还多一份跨迭代的 scale 与 amax 历史，每层约 80 KiB，要进 checkpoint。

核心问题是：

> **Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节，有哪些办法省，各花什么代价？[^q3] 换成 Megatron-LM + TE，哪些算子换了实现，换来什么、付出什么？[^q4]**

实践：这一篇没有配套脚本。读 torchtitan 的 `models/common/feed_forward.py` 与 `megatron/core/fusions/fused_swiglu_triton.py` 的 `TritonSwiGLUFunction`，对照两种 SwiGLU 写法各保存了什么；在 CPU 上打印一个算子为反向保存的张量，用[《带反向的算子》](/operators-with-backward.html)的配套代码。

### 3. 训练算子与推理算子的对比

在前两篇的事实上做对照：先找原因，再逐项对照，最后看怎样组织。两边的差别大多能追到两个问题：这个算子要不要反向，它的行数 M 多大、每步变不变。**训练和推理的算子是不是分开的？**

这一篇会讨论：

- 根源一，要不要反向：同一行 SwiGLU，训练返回新张量、把输入留给反向（Megatron-LM 一层存 448 MiB），推理写进调用者预先分配的输出、什么都不存；RMSNorm 多返回一个 `rstd`；每个线性层多出 dgrad、wgrad 两次 GEMM；
- prefill 说明根源不止一个：它的 M 也是 8192，瓶颈和训练一样，签名和保存却和 decode 相同；
- 根源二，M 多大：`gate_up` 投影在 M = 8192 时是 2493 FLOP/字节，在 M = 64 时是 62.9，H100 的拐点约 295。训练缺算力，靠 FP8 提算力、靠重计算省显存；decode 缺带宽，靠低比特少读字节、靠攒 batch；
- 根源二，M 变不变：CUDA Graph 两边都用。torchtitan 把一次更新的前向加反向录成一张，形状不许变；vLLM 按 51 个 token 数各录一张，向上补齐，所以补齐行不能有副作用、输出要预先分配；
- 逐项对照：契约形式、保存、融合边界、验收、权重格式、瓶颈、CUDA Graph、确定性（训练要两次运行相同，推理要批不变）各由哪个根源推出。推不出的单列：KV cache 与分页、采样来自逐个 token 生成，库来源是各家的分层选择；
- 共享的部分：同一套 schema 与数学语义（`native_functions.yaml` 2585 条定义，训练多用 209 条名字带 `backward` 的定义和 688 条求导规则）、PyTorch 原语与编译器的前端和代码生成、cuBLAS 的 GEMM 与 FlashAttention 一族的前向（prefill 与训练前向的形状相近）、NCCL；
- 结论：契约统一、实现分离。参考实现只写一份，kernel 按负载分组；代价是训推不一致，同一个 RMSNorm，PyTorch 的 kernel 舍入一次、vLLM 的参考实现舍入两次，结果差 bf16 的一格。

核心问题是：

> **训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？[^q5]**

实践：这一篇没有配套脚本。把《推理侧算子》与《训练侧算子》的两张来源表逐行对齐，标出每一行是同一个 kernel、同一个库的不同 kernel，还是不同的库；再给每一处不同标上由哪个根源推出，推不出的单列。

### 4. 算子库的分层与归属

治理的第一步是分清每个算子归谁。**算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？**

这一篇会讨论：

- 四层：硬件厂商的基础库（cuBLAS、cuDNN、NCCL 及其他厂商的同类库）、独立的领域算子库（FlashAttention、FlashInfer、DeepGEMM、TE）、深度学习框架与编译器（ATen、Inductor）、引擎专属算子（vLLM 的 `csrc`、SGLang 的 kernel 包、Megatron 的 `fusions`）；
- kernel 技术栈是与分层正交的维度：任何一层都可以用 CUTLASS 或 Triton 写，它们本身不放算子；一个库以哪种 kernel 语言为主，按所在的层定（本系列的归纳）：引擎的小算子用 Triton、热点用 CUTLASS 或 CuTe DSL，领域库集中在能榨干硬件的写法，训练框架默认只写 PyTorch 原语；
- 每层的维护者、发版节奏（按 tag 日期算：NCCL 约 14 周一个小版本，PyTorch 约 8 周，TE 约 4 周，两个引擎 2 周出头，FlashInfer 约 1.5 周）、二进制交付方式；下层的版本要经上层逐级钉版本才到达引擎，一处修复合入引擎最晚 23 天到用户，合入 NCCL 要 309 天；用两个锚点表上的每一格对号入座；
- 层间契约的四种形式：精确的 wheel 版本、版本范围加运行时探测（Megatron-LM 的 142 处 `is_te_min_version`）、C ABI（vLLM 的 pynccl）、算子 schema 与 Python API；
- 组织边界：算法、框架、kernel 团队与硬件厂商之间，接口契约和性能验收标准签在哪一层；新模型为什么先用 PyTorch 原生实现跑通作为正确性基准，再按收益逐步下沉；
- **Java 经验参照**：JDK、Apache Commons 一类公共库、应用框架、业务代码的分层；对得上的是「越往下越稳定、越往上越贴业务」，对不上的是算子的下层（厂商库）往往是闭源二进制。

核心问题是：

> **两个锚点表里的每一格，分别属于哪一层、由谁维护？[^q6] 框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？[^q7]**

实践：这一篇没有配套脚本。读 vLLM 的 `cmake/external_projects/`、`requirements/cuda.txt` 与 SGLang 的 `python/pyproject.toml`，列出两个引擎各依赖哪些算子库、怎样接入。

### 5. 算子的放置判据

把「一个算子该放哪一层」变成可以逐条检查的判据。**一个新写的高性能算子，应该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商？**

这一篇会讨论：

- 六条判据：与引擎私有状态的耦合（KV cache 的分页布局、调度器的索引）、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属；
- 逐个判定七个算子：KV 写入（`reshape_and_cache_flash`）、FP8 块量化 GEMM、decode attention、RMSNorm、custom all-reduce、MoE、采样；
- 判据冲突时以哪条为准：状态耦合优先，因为跨层传递私有数据结构的接口代价最高；状态耦合高时先问能不能拆，读状态的 kernel 由库定义显式接口、翻译层留在引擎（decode attention、采样），拆不开的留在引擎（KV 写入）；
- 放错层的代价不对称：放得太低，模型一改就要等下层发版，缺的功能补不上（FlashInfer 的采样 kernel 把行号算进随机数，带种子的请求只能改用 vLLM 自己的实现）；放得太高，多个引擎各写一份、各修一遍 bug（SGLang 的 custom all-reduce 与 MoE Triton kernel 都改编自 vLLM）。后者事后可以下沉，前者带着私有状态就很难收回，所以拿不准时先放高一层；
- 附录：一个算子实际落在哪一层，怎样从日志和条件判断里确认。

核心问题是：

> **`reshape_and_cache` 为什么留在 vLLM 里，而 FP8 block GEMM 可以交给 DeepGEMM？用六条判据逐条说明。[^q8]**

实践：这一篇没有配套脚本。拿自己框架里最近新加的三个算子，按六条判据填一张表，看结论与它们现在所在的位置是否一致。

### 6. 算子在库之间的流动

把视角从一个框架拉到整个生态。**一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？**

这一篇会讨论：

- 贯穿例子：融合 all-reduce + RMSNorm 最早是 TensorRT-LLM 的内部 kernel，2025-06 移植进 FlashInfer，SGLang 在模型层、vLLM 以编译 pass 接入，vLLM 从接入到默认打开用了 215 天；
- 下沉：条件是复用面大、接口能不带引擎私有状态、引擎不再频繁改它、库团队能承担回归；下沉分三步（库里有了、引擎切过去并保留回退、引擎删掉自己的），到第三步维护负担才真正转移：PagedAttention 走完了三步，custom all-reduce 只被复制；
- 上浮：拿回的程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎；vLLM 的 FlashAttention 一直是分支，装着上游没有的接口参数（`cp_world_size`、`s_aux`）、自己的 CMake 构建与包名、stable ABI 绑定；DeepGEMM 先钉上游 160 天，2026-09-15 因为上游正式版丢了两处移植，也改成了分支；
- 跨引擎复用：vLLM 与 SGLang 同时依赖 FlashInfer 却钉在不同版本，同一个 `allreduce_fusion` 两边各写一份接入代码：vLLM 默认打开、先试 `mnnvl` 后端，SGLang 在 H100 上默认不开，只在 Blackwell 上对名单里的 22 个架构等自动打开（Llama 不在内），H100 单机打开后用 `trtllm` 后端；各自升级、各自回滚；kernel hub 这种按 kernel 分发的方式对复用意味着什么；
- 下沉到框架：torchtitan 删掉自己的 Triton RMSNorm、改用 `nn.RMSNorm`，PyTorch 随后合入 `_fused_rms_norm`，签名不变，torchtitan 不改代码就拿到融合 kernel；
- 三种代价，以及下沉之后出了问题由谁止血：引擎留着不融合的路径，才能按条件关掉默认值等库发版；
- 一次迁移的五步（判断何时迁、接口适配、双实现对拍、切换开关、删除旧实现）与迁移后的三类坑（数值不一致、版本错配、静默回退）。

核心问题是：

> **vLLM 对 FlashAttention 一直维护自己的分支，对 DeepGEMM 先钉上游、五个月后也改成了分支，为什么？[^q9]**

实践：这一篇没有配套脚本。在 GitHub 上比较 vLLM v0.35.0 钉住的 `vllm-project/flash-attention` 提交与上游 FlashAttention，看分支独有的提交改了什么（接口参数、构建、绑定）。

### 7. 数值契约与训推一致

讲「结果对不对」的标准。**推理结果和训练结果对不上，什么时候是 bug、什么时候是可以接受的误差？**

这一篇会讨论：

- 按数据类型分档的容忍度：`vllm/ir/tolerances.py` 的默认表（float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 放宽到 1.6e-2，float8_e4m3fn 1e-1），以及 RMSNorm 在 32768×16384 这类大形状上为什么要单独放宽；
- 不一致的根子是规约顺序：浮点加法不满足结合律，末位差在两个候选 token 的 logit 足够接近时会翻转贪心解码的 argmax；
- 三种不一致：同一实现在不同 batch 组成下不同（`rms_norm` 按 token 数选线程数、attention 按 batch 组成切分 KV、cuBLAS 按形状选 split-K）、不同实现之间不同（同一引擎里的手写 kernel 与编译路径，训练器与推理引擎）、精度格式不同（FP8 对 bf16，偏差有方向）；同一输入多次运行不同（非确定性）作为对照，与批不变分开判别；
- RL 后训练作为核心案例：rollout 用推理引擎、训练用训练框架，同一份权重算出的 logprob 在 dense 模型上因规约顺序每 token 差 1e-4 到 1e-3，「推理 FP8、训练 bf16」再大一到两个数量级（[《RL 后训练基础设施（08）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）；
- 批不变模式：非量化线性层与 LM head 在所有 CUDA 架构上直接调用 Triton 的 persistent matmul，因为关掉 split-K 还不能让 cuBLAS 在所有形状上都批不变；其余经 ATen 的矩阵乘，在 Ampere 上换成 Triton 实现，在 Hopper 与 Blackwell 上只关 split-K；attention 后端要声明支持批不变，KV 方向不切分；all-reduce 只用 custom all-reduce，按 GPU 编号的先后相加；
- 四级一致性（跨实现逐位相同、同实现批不变、容忍度内、分布一致）各要付出的性能，框架默认承诺到哪一级，谁来签字。

核心问题是：

> **同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？[^q10] vLLM 的批不变模式在 Hopper 上已经关掉了 cuBLAS 的 split-K，为什么线性层还要换成自己的矩阵乘？[^q11]**

实践：读 `vllm/model_executor/determinism/batch_invariant.py` 的 `enable_batch_invariant_mode`；在 CPU 上把同一个 fp32 规约按两种分块顺序求和，比较结果的末位差；有 compute capability 8.0 以上的 GPU 时，用 vLLM 对比一个请求单独跑与混在 64 个请求里跑的逐 token logprob，再打开 `VLLM_BATCH_INVARIANT=1` 比一次。

### 8. 调优配置与性能回归

讲运行期的性能治理。**怎样保证线上选到的是最快且正确的实现，并且下个版本不会悄悄变慢？**

这一篇会讨论：

- 一次 MoE 调用怎样拿到分块参数：`fused_moe/configs/` 下的 369 个 JSON 按（专家数、中间维度、GPU 型号、量化方式、块形状）命名，按当前 batch 大小取最近的键，找不到文件时退回 `get_default_config`；
- 调优配置怎样生成：`benchmark_moe.py --tune` 在目标卡上对 18 个 batch 大小各测 1920 个组合，一个文件只覆盖一组形状、型号与量化方式；
- 调优配置的生命周期：文件里没有 kernel 的版本（94 个文件带的 `triton_version` 加载时被丢掉），kernel 改了照样被加载，还可能决定新代码路径开不开（swap-AB、权重走 TMA）；另有 9 个文件的名字加载器永远拼不出；
- 四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune，各自的可解释性、冷启动代价和过期能否被发现；
- 性能回归体系：kernel 层与引擎层两组基准都要手动运行，比较脚本不以失败退出；一次退化按「后端 → 调优文件命中 → kernel 层对比 → 换配置复原」逐层追，线性层可用 `VLLM_DISABLED_KERNELS` 排除某个 kernel 类，MoE 用 `--moe-backend` 固定后端、用 `VLLM_TUNED_CONFIG_FOLDER` 换配置；
- 性能门禁：vLLM 自己的 CI 拦不住变慢，可以给主力用例设一道。基线放进仓库、按机型分开存，阈值由同一版本重复运行的波动定，换基线要写原因、有人签字；两个现成的例子是 SGLang 在测试里写死单边界限、Megatron-LM 存基线文件并取上下 5%。

核心问题是：

> **一个新 GPU 型号上线，MoE 层没有对应的调优文件，会发生什么、怎样发现？[^q12] 怎样让变慢的改动合不进来？[^q13]**

实践：读 `vllm/model_executor/layers/fused_moe/fused_moe.py` 的 `get_config_file_name`、`get_moe_configs` 与 `benchmarks/kernels/benchmark_moe.py`，找出配置缺失时走的默认路径和那条警告；在 CPU 上给配置目录做一次体检：列出每个文件名能不能被加载器拼出来、带不带 `triton_version`、最后一次修改的日期；再用这一篇给的一百行以内的脚本录一条基线，喂一组慢 5% 的数，看它以失败退出。

### 9. 依赖、构建与交付

讲构建期的工程交付：版本由谁钉，二进制在什么时候编，编出来的和用户的机器对不对得上。**一个 kernel 改动从合入到用户能用，中间要经过什么？**

这一篇会讨论：

- 一个 vLLM 部署里和算子有关的二进制从三处来：构建时编进 wheel 的扩展库、安装时 pip 装进来的预编译包、运行时写进磁盘的 JIT 缓存；同一个 v0.35.0 有两种交付形态，`pip install vllm` 只带 FlashInfer 的源码，官方 Docker 镜像另装了预编译包；
- 外部库的三种接入方式：按 commit 从源码构建（vLLM 的 8 个 `external_projects`，7 个钉自己组织下的仓库、1 个钉上游）、pip 钉版本（`flashinfer-python==0.7.6.post1`，预编译包不在 PyPI 上，官方 Docker 镜像在构建时用 `flashinfer download-kernels` 装）、运行时接入（vLLM 的 `vllm.general_plugins` 与 `vllm.platform_plugins` 插件；SGLang v1.0.1 经 Hugging Face 的 `kernels` 包从 Hub 下载 kernel，默认关闭）；
- JIT 编译与预编译两种分发方式：FlashInfer 首次调用时编译、缓存在 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`，路径带版本号，两个引擎各编各的；预编译的 `.so` 放在 `flashinfer-jit-cache`，NVIDIA 现成的 kernel 放在 `flashinfer-cubin`；
- ABI：一个 `.so` 要和 Python、libtorch、CUDA 对齐。wheel 是 `cp38-abi3`，一份给所有 Python 版本；libtorch 一侧用 stable ABI，PyTorch 2.11 及以后都能加载；DeepGEMM 的扩展从 64 个 libtorch C++ 符号减到 0，五份 `.so` 就合成了一份；
- 架构列表、编译时间与包体积的取舍：vLLM 靠压缩存放、少编架构、少编模板实例，把 wheel 从 320.8 MiB 降到 204.9 MiB；
- 构建与加载错误按时刻查：构建时、导入时的 `undefined symbol`、调用时的 `no kernel image`，以及不报错但没用上的；
- 升级一个外部库（FlashInfer 0.7.4 → 0.7.6）要改哪里、上线后第一次启动多做什么，以及为什么四天后又升到 0.7.6.post1。

核心问题是：

> **vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？引入一个外部算子库时，按 commit 构建、pip 钉版本、运行时接入三种方式各适合什么情况？[^q14]**

实践：读 vLLM 的 `cmake/external_projects/vllm_flash_attn.cmake` 与 `CMakeLists.txt` 里 `_C_stable_libtorch` 的那一段；在 CPU 上用 `pip download flashinfer-python==0.7.6.post1 --no-deps` 看 wheel 里带了什么。

### 10. 算子的准入与生命周期

把前面几篇串成一个算子从进入到退出的全过程。**一个新模型带来一个新算子，它要过哪些关口才进入稳定集合，什么时候删？**

这一篇会讨论：

- 一个算子在 vLLM 里的五个状态：提议（模型代码里的原语组合，作为参考实现）→ 实验（kernel 已经合入，要显式打开开关才会用上）→ 默认（层里的条件函数、平台分支或某个优化级别的编译 pass 不用配置就会选它）→ 弃用 → 删除；PyTorch 的稳定集合则是 `native_functions.yaml` 里带 `core` 标签的算子，是对编译器后端的接口承诺；
- 贯穿例子 `fused_add_rms_norm_static_fp8_quant`：2024-11 随一个融合 pass 合入，之后在 NVIDIA 上被 Inductor 生成的融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删；
- 进入 vLLM 的三种接法：`CustomOp` 的平台分支、层里的条件函数、编译 pass。以 GDN prefill 的手写 kernel（PR #69135）为例走一遍：8 个文件连成一条链，测试写两层；正确性由 CI 按容忍度比对签字，性能基准不在 CI 里，要作者自己跑、评审者判断；
- 评审流程：vLLM 由 `.github/CODEOWNERS` 指派评审者（没有覆盖 `/csrc` 的总条目），PyTorch 另有 `merge_rules.yaml`；用[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里的团队契约对号入座；
- 从实验到默认，代码上只改一行，成本在证据：FlashInfer 的采样 kernel 第一次只凭「更快」成为默认，不到一年因非法内存访问撤回，第二次附上根因、异常输入检查和两种设置都跑的 CI 才放回去；
- 弃用与删除：vLLM 的弃用政策只管用户可见的开关，标弃用并写明删除版本、下一个小版本默认关闭、再下一个小版本才删；kernel 没有调用者之后可以一次删掉，沿准入链倒着拆（CUDA PagedAttention 在 2026-07-02 删除）；PyTorch 删一个 ATen 算子要在兼容性检查的 allowlist 里加带日期的豁免，core 算子不能豁免；
- 一次还在进行的弃用：vLLM IR 在 2026-10 被上游标为弃用，先让 `--ir-op-priority` 打警告、功能不变，再按引用链迁走调用方；警告里写的删除版本 v0.34.0 已过，v0.35.0 里代码仍在。

核心问题是：

> **一个新模型带来一个新算子，从 Day-0 跑通到进入稳定集合，要依次满足哪些条件？[^q15]**

实践：这一篇没有配套脚本。在一份完整的 vLLM 克隆上用 `git log` 追两个算子：CUDA PagedAttention 从进入到删除的提交，RMSNorm 与量化融合从合入到被 Inductor 取代的提交，看参考实现、测试、基准与删除各在什么时候出现。

### 11. 多硬件生态的形态与兼容

讲同一个框架怎样同时服务多种硬件生态。**新硬件的适配工作应该落在哪一层，面对算子分布形态不同的几种生态，框架怎样同时兼容？**

这一篇会讨论：

- 不同硬件生态里各层算子由谁提供：Llama 一层在 CUDA、ROCm、XPU、TPU、CPU 五个平台上的来源，独立的领域算子库是否存在、硬件厂商的库覆盖到哪一层、kernel 代码放在主仓库里还是外部包里（按各家公开文档与源码比较）；
- 接入机制：PyTorch 的 `PrivateUse1`（先实现 12 个分配、视图与拷贝算子，其余靠组合实现或 CPU 回退）、vLLM 经 `vllm.platform_plugins` entry point 发现的 out-of-tree 平台插件；贯穿例子是一块虚构的新卡 `mycard`：插件用 `@RMSNorm.register_oot` 登记自己的 RMSNorm，用 `get_attn_backend_cls` 给出 attention 后端，再确认 `custom_ops` 开着，验收算得对、而且手写 kernel 真被选中；
- 覆盖矩阵：算子 × 数据类型 × 硬件 × 格式，缺口怎样回退，回退要不要报错；vLLM 低比特线性层按格式分九张表、每张按平台列候选，共 110 个条目、85 个类，插件平台不在任何一张表里，要用 `register_linear_kernel` 自己登记；四条回退路径（参考实现、模拟实现、组合实现、`cpu_fallback`）的代价差到数量级，attention 没有可退的参考实现；LoRA 与 MoE 默认也跑不起来，各要补一个入口；
- 名字对上不等于语义对上：hipify 把 CUDA 源码改名成 HIP，改不了 warp 宽度，写死 32 的规约在 64 线程的卡上让 RMSNorm 输出偏大 41%，不报错；
- 框架层怎样设计，才能同时对接几种形态的生态，又不让硬件差异进入框架核心。

核心问题是：

> **接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？[^q16]**

实践：读 `vllm/model_executor/custom_op.py` 的 `register_oot` 与 `dispatch_forward`，在 CPU 上写一个 `RMSNorm` 的子类登记进去，打印构造出来的类名和 `_forward_method`，看 `custom_ops` 取不同值时走到哪个前向。

### 12. 一个理想的算子选择层

从前面各篇和《算子开发》核实过的现状出发，讨论从零组织一个覆盖全部算子的算子层时，哪些东西该做成一套、哪些该分开。这一篇是设计讨论，不是源码分析：事实（vLLM v0.35.0 的源码、上游的 RFC 与 PR）都带出处；主张写在标着「主张」的提示块里，描述的东西 vLLM 里没有，只用一个 CPU 脚本跑过简化的版本。**照前面核实过的现状，一个算子层该怎样组织？**

这一篇会讨论：

- 现状里的两类差异：
  - 必然的：做决定的时间点由实现绑了什么决定（持久布局、本步属性、图的形状、什么都不绑），并带出有没有兜底、能力检查拆不拆、候选要不要常驻、用日志还是计数观测四项差异，论证在《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)里；
  - 偶然的：能力声明返回什么（五种形式）、覆盖入口放在哪（五个配置类、`additional_config` 加环境变量）、选中了谁记在哪、成功时留不留拒绝理由、做不了时报错还是退回，是同一件事在各处的不同写法；
- 不该统一的是做决定的时间点：一套机制管不了三种时间点；
- vLLM IR 为什么被撤：它只管什么都不绑的那一类小算子，换来登记了就进比对、部署者能排顺序，付出调用路径多一层、一批 pass 和 9 个跟着它写的融合文件；被选的小算子融进别的算子以后，收益没了，成本还在，这也是上游在 RFC #42770 里给的理由之一。由此得到两条限制：不改变调用路径，不引入新的中间表示和 pass；
- 该统一的三项底座：
  - 契约：每个算子一份参考语义和判定方式，写在算子旁边，登记的实现自动进入比对；
  - 选择协议：候选带理由地声明能力，选择方返回含拒绝理由的选择记录，覆盖入口是按选择点命名的有序名单加禁用名单；各选择点仍在自己的时间点选；
  - 树外登记：v0.35.0 里插件面对十三个入口、四种形式，收成加候选、换整个类、换整个模型三种，登记时写明位置；交付方式不纳入统一；
- 头部模型与长尾模型分轨：RFC #42770 与 RFC #44219 定下的方向，v0.35.0 里 20 个模型已有 37 个厂商子目录；主张是分轨分的是决定权，两轨共用 kernel 与契约；
- 一个选择点按主张改完：拿低比特线性层的一张候选表，改造前后各跑一遍。默认的选择不变；部署者能先用 Marlin 又留着 Machete 作后备；名字拼错启动就报错；插件能排到用得上的位置；算错的插件实现由契约抓出来；
- 这套主张站不住的地方：六条，排第一的是选择协议落地时容易长成所有选择都要经过的一层新抽象；
- 落地第一步：三处小改动，不加命令行参数、不改调用路径，都落在上游已经开着的 issue 上。第一处是把线性层选择循环攒下的拒绝理由随结果一起返回。

核心问题是：

> **vLLM v0.35.0 里选实现的机制有十来套，它们之间的差异，哪些是算子本身决定的，哪些只是各写各的？[^q17] 从零设计一个覆盖全部算子的算子层，该统一什么、该分开什么？[^q18]**

实践：照这一篇第九章的代码，在 CPU 上写一个留下选择记录、能给有序名单的选择点，登记一个故意算错的候选，看选择协议和契约各能发现什么。再拿《多实现的选择与回退》的[选择机制一览表](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)，逐行写下这套机制绑了什么、什么时候定；再用这一篇小结里的对照清单，逐条核对自己引擎或硬件插件的算子层。

### 13. 系列总结与通关自测

这里把各篇正文压成一张「问题 → 结论 → 必记数字」的表。判断题、跨篇综合题和面试题验能否说清取舍；[RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)验能否交付两个消费方都能复验的契约、门禁和迁移记录。


## 贯穿全系列的实践线

贯穿全系列的对象是**两张锚点表和一个 RMSNorm**：每篇回来补一层。各篇的实践分为 CPU 小实验和指定路径的源码阅读；最后在 [RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)里，把注册、数值契约、选路和回滚串起来。

| 篇 | 动手做什么 | 要看到的东西 |
|---|---|---|
| 《推理侧算子》 | 读 attention 后端与 all-reduce 的源码，算消息大小 | prefill 与 decode 共用的调用 · 两步的 all-reduce 各走哪个实现 |
| 《训练侧算子》 | 读两种 SwiGLU 写法的源码，对照各为反向保存了什么 | 前向保存了什么 · FP8 保存省多少 |
| 《训练算子与推理算子的对比》 | 对齐两张来源表 | 同一 kernel / 同库不同 kernel / 不同库 |
| 《算子库的分层与归属》 | 列出 vLLM 与 SGLang 依赖的算子库 | 每个库所在的层与接入方式 |
| 《算子的放置判据》 | 按六条判据给三个算子填表 | 判据结论与实际位置是否一致 |
| 《算子在库之间的流动》 | 比较 vLLM 的 FlashAttention 分支与上游 | 分支上多了什么 |
| 《数值契约与训推一致》 | CPU 上用两种顺序做同一个规约；有 GPU 时对比单独跑与成批跑 | 末位差从哪来 · 批不变模式消掉了什么 |
| 《调优配置与性能回归》 | 追 MoE 配置缺失时的路径；给配置目录做一次体检；跑一个最小的性能门禁 | 默认配置 · 谁会发现 · 加载器读不到的文件 · 变慢时以失败退出 |
| 《依赖、构建与交付》 | 下载 FlashInfer wheel 看内容 | 预编译与 JIT 的分工 |
| 《算子的准入与生命周期》 | 追 PagedAttention 与 RMSNorm 量化融合的提交历史 | 进入、被取代、删除各在什么时候 |
| 《多硬件生态的形态与兼容》 | 登记一个 `RMSNorm` 的子类，换 `custom_ops` 的取值 | 不改模型代码换上自己的 kernel · 登记了不等于会走到 |
| 《一个理想的算子选择层》 | CPU 上写一个留记录的选择点，登记一个算错的候选；按对照清单核对一个算子层 | 协议管谁来算、契约管算得对不对 · 哪些选择点插件进不去 |

表：各篇末尾「实践」对应的动手内容

所有涉及 GPU 时间的数字（kernel 耗时、各库的时间占比、批不变模式的性能代价）都引用论文、官方文档或公开基准，并注明来源与日期；CPU 上的计时只用来验证门禁机制，不代表目标卡的性能。

与它平行的源码阅读线：

| 篇 | 项目 | 源码位置与看点 |
|---|---|---|
| 《推理侧算子》 | vLLM v0.35.0 | `vllm/v1/attention/backends/flash_attn.py` · `vllm/v1/worker/gpu/`（Model Runner V2） · `csrc/torch_bindings.cpp` · `vllm/platforms/cuda.py` 的 attention 后端优先级 · `vllm/distributed/device_communicators/cuda_communicator.py` |
| 《训练侧算子》 | torchtitan v0.5.0、Megatron-LM core_v0.21.0、TE v2.22.0 | `torchtitan/models/common/` · `megatron/core/fusions/` · `transformer_engine/pytorch/attention/`、`module/base.py` 的 `get_extra_state` |
| 《训练算子与推理算子的对比》 | PyTorch v2.14.0 | `tools/autograd/derivatives.yaml` · `_fused_rms_norm` 与 `_fused_rms_norm_backward` |
| 《算子库的分层与归属》 | vLLM v0.35.0、SGLang v1.0.1 | `cmake/external_projects/`、`requirements/cuda.txt` · `python/pyproject.toml` |
| 《算子的放置判据》 | vLLM v0.35.0 | `csrc/cache_kernels.cu` 的 `reshape_and_cache_flash` · `vllm/utils/deep_gemm.py` |
| 《算子在库之间的流动》 | vLLM v0.35.0、FlashInfer v0.7.6.post1 | `cmake/external_projects/vllm_flash_attn.cmake`、`deepgemm.cmake` · `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` · `flashinfer/comm/` |
| 《数值契约与训推一致》 | vLLM v0.35.0 | `vllm/ir/tolerances.py` · `vllm/model_executor/determinism/batch_invariant.py` |
| 《调优配置与性能回归》 | vLLM v0.35.0 | `vllm/model_executor/layers/fused_moe/configs/`、`fused_moe.py` · `benchmarks/kernels/benchmark_moe.py` |
| 《依赖、构建与交付》 | vLLM v0.35.0、FlashInfer v0.7.6.post1 | `CMakeLists.txt` 的 `_C_stable_libtorch` · `vllm/plugins/__init__.py` · `flashinfer/jit/env.py` |
| 《算子的准入与生命周期》 | vLLM v0.35.0、PyTorch v2.14.0 | `tests/kernels/`、`.github/CODEOWNERS`、`docs/contributing/deprecation_policy.md` · `native_functions.yaml` 的 `core` 标签、`test/forward_backward_compatibility/check_forward_backward_compatibility.py` |
| 《多硬件生态的形态与兼容》 | vLLM v0.35.0、PyTorch v2.14.0 | `vllm/platforms/__init__.py`、`vllm/model_executor/custom_op.py` · `PrivateUse1` 分发键 |
| 《一个理想的算子选择层》 | vLLM v0.35.0 | `vllm/platforms/interface.py` · `vllm/model_executor/hw_agnostic/custom_op.py` · `docs/design/plugin_system.md` · 上游 RFC #42770、RFC #44219 与 PR #63371 的讨论 |

表：各篇的源码阅读位置


## 前置要求与说明

### 前置要求

- 读过[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)，至少是其中的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)、[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)与[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)：知道契约、参考实现、容忍度、按平台选实现和回退各指什么；
- 会用 Roofline 判断一个 kernel 是算力受限还是带宽受限（[《GPU Kernel 工程（01）：GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)；本系列在用到 GEMM 算术强度的地方会复述所需的最小集）；
- 理解 PyTorch 的算子系统：schema、DispatchKey、自定义算子、Meta 与 Fake 实现（[《Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)、[《扩展 PyTorch（上）——C++ 扩展与自定义算子》](/extending-pytorch-cpp-extensions-and-custom-operators.html)）；
- 知道 `torch.compile` 的三段与融合的收益来源（[《编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）；
- 见过推理引擎里的算子：融合、量化 GEMM、attention 后端、CUDA Graph（[《大模型推理系统揭秘（07）：GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《量化 GEMM——W4A16、FP8 与 NVFP4》](/quantized-gemm-w4a16-fp8-and-nvfp4.html)、[《融合与 MoE——GEMM 之外的 kernel》](/fused-and-moe-kernels.html)）；
- 见过训练引擎的显存账与重计算（[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)）。

不要求：

- 会写 CUDA kernel；
- 用过 torchtitan、Megatron-LM、SGLang 或 Transformer Engine；
- 了解 FlashInfer、DeepGEMM 等库的内部实现。

### 框架与版本基线

括号内为 GitHub 公开 Release 日期（北京时间）。

- **PyTorch v2.14.0**（2026-09-02）：算子契约、Dispatcher、`torch.library`、SDPA 与 FlexAttention；
- **vLLM v0.35.0**（2026-12-08）：推理侧锚点，`CustomOp`、kernel 选择、编译 pass、批不变模式、外部项目构建；
- **SGLang v1.0.1**（2026-12-22）：kernel 依赖与 JIT kernel，作为 vLLM 的对照；
- **FlashInfer 0.7.6.post1**（2026-12-04）：独立领域算子库的代表，vLLM v0.35.0 钉住的版本；SGLang v1.0.1 钉的是 0.7.7；
- **torchtitan v0.5.0**（2026-12-22）：训练侧锚点之一，PyTorch 原生组件的训练做法；
- **Megatron-LM core_v0.21.0**（2026-12-17）：训练侧锚点之二；
- **Transformer Engine v2.22.0**（2026-12-18）：训练侧的领域算子库。

硬件以 **H100 SXM**（80 GB HBM3，BF16 dense 约 989 TFLOPS，HBM 带宽 3.35 TB/s，Roofline 拐点约 295 FLOP/字节）为默认分析对象，Blackwell 只在后端选择不同的地方出现。各项目都在快速迭代，正文以**构成、判据与取舍**为主，源码引用只到目录、类与函数，不引用行号。

### 关于 vLLM IR

vLLM IR（`vllm/ir/`）是 vLLM 在模型层和各家 kernel 之间加过的一层：一个算子有一份用 PyTorch 原语写的参考实现，各家实现登记在它名下，由一张优先级表决定用哪个。上游在 2026-10 把它标为弃用（[PR #63371](https://github.com/vllm-project/vllm/pull/63371)），v0.35.0 里 `rms_norm` 等五个算子仍走它，但不再接收新算子。

本系列主要在三处用到它：《数值契约与训推一致》引用它的容忍度表，《算子的准入与生命周期》把这次弃用当作一个例子，《一个理想的算子选择层》看它的收益与代价。新写一个算子的做法见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#1-为什么要有-customop)。

### 关于其他硬件

正文的例子以 NVIDIA GPU 为主，因为两个锚点框架的默认路径在它上面。ROCm 在 vLLM 里有完整的平台实现，领域库由 AMD 的 AITER 提供，作为「非 CUDA 平台怎样接入」的例子出现在《多硬件生态的形态与兼容》里；其他硬件只在生态形态的比较中出现，依据各家公开的文档与源码。

### 关于 SGLang

SGLang 与 vLLM 在算子层的做法大体相同，本系列不对它做逐篇的源码对照，只在依赖、交付与跨引擎复用这三处作为对照出现：它把更多 kernel 交给独立的包与外部库，这在《依赖、构建与交付》《算子在库之间的流动》里正好是 vLLM 的反面。


## 章节目录

1. [《推理侧算子》](/inference-side-operators.html)
2. [《训练侧算子》](/training-side-operators.html)
3. [《训练算子与推理算子的对比》](/training-vs-inference-operators.html)
4. [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)
5. [《算子的放置判据》](/operator-placement-criteria.html)
6. [《算子在库之间的流动》](/operators-flowing-between-libraries.html)
7. [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)
8. [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)
9. [《依赖、构建与交付》](/dependencies-build-and-delivery.html)
10. [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)
11. [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)
12. [《一个理想的算子选择层——该统一什么、该分开什么》](/an-ideal-operator-selection-layer.html)
13. [《系列总结与通关自测》](/operator-engineering-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一个训练或推理框架的算子层——无论是从零设计的、从别人手里接过来的，还是在评审和面试里被追问的——读者应该能够回答：

| 读者带着的问题 | 去哪一篇 | 那一篇给的答案 |
|---|---|---|
| 推理引擎跑一步，每个算子来自哪个库？ | [《推理侧算子》](/inference-side-operators.html) | prefill 与 decode 的逐算子来源，形状带来的三处差别，推理特有的五类契约（哪几类训练也有） |
| 训练框架跑一步，每个算子来自哪个库？ | [《训练侧算子》](/training-side-operators.html) | PyTorch 原生的逐算子来源，训练侧多出的状态：反向、保存的张量、重计算、优化器；换成 Megatron-LM + TE 时哪几行变了 |
| 训练和推理的算子是不是分开的？ | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) | 两个根源：要不要反向，M 多大、变不变；每一处分叉由哪个根源推出，哪几处推不出；共享什么、怎样组织 |
| 算子库分几层管理？各层归谁？ | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) | 四层的定义、发版节奏、维护归属、团队契约 |
| 这个新算子该放进哪一层？ | [《算子的放置判据》](/operator-placement-criteria.html) | 六条判据、七个算子的逐个判定，以及放错层的两个方向各付出什么 |
| 什么时候该把算子沉到下面，什么时候又要拿回来？ | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) | 下沉、上浮、跨引擎复用的条件、代价与案例，一次迁移的五步 |
| 结果对不上，是不是 bug？ | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) | 三种不一致的判别与各级一致性的代价 |
| 线上是不是最快的实现？会不会悄悄变慢？ | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) | 选择策略、调优配置的生命周期、回归体系、性能门禁 |
| 外部算子库怎样引入和升级？ | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) | 三种接入方式、JIT / AOT、ABI 与包体积的取舍，构建与加载错误怎样查 |
| 新算子怎样进入稳定集合，什么时候删？ | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) | 各关口的准入条件、进默认要拿出的证据、评审流程、下线方式 |
| 新硬件怎样接入？不同硬件生态怎样同时兼容？ | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) | 生态形态的差异、接入机制、覆盖矩阵与回退 |
| 从零设计一个算子层，该统一什么、该分开什么？ | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) | 现状里必然的与偶然的两类差异，时间点不统一、三项底座统一的主张，一个改完的例子，以及主张的弱点和落地第一步 |

表：读者带着的十二个问题各去哪一篇

最终目标是四种能力：

1. **拆解能力**：拿到任何一个框架，能把一步训练或推理里的每个算子追到它最终的 kernel、所属的库和维护者，说清它的契约多出了哪几样东西；
2. **决策能力**：一个新算子来了，能按判据决定它放在哪一层、归谁维护、外部库以哪种方式引入、什么时候下沉到更通用的库或拿回来自己维护；
3. **治理能力**：能交付数值契约及反例、带分母和负责人的覆盖表、带基线与阈值的性能门禁，以及改默认、回滚和删除的验收记录；
4. **生态建设能力**：能让两个消费方用各自的薄适配器跑同一份契约测试，交付支持版本与设备矩阵，明确谁发版、谁签集成、谁负责缺口、谁在回归时止血。以[《系列总结与通关自测》中的 RMSNorm 任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)的产物验收。

这是 AI-Infra 引擎层在「算子」这个横截面上的总结：训练与推理两条线在这里第一次被放在同一张表上比较，引擎与它依赖的算子库在这里第一次被当作一个生态来看。


[^q0]: 分三步回答。两类负载：训练与推理共享契约与下层的 GEMM、通信库，分叉大多来自两个根源，要不要反向，以及 M 多大、变不变。治理：算子库分为硬件厂商库、独立领域库、框架与编译器、引擎专属四层，按六条判据决定归属；用容忍度与可选的一致性模式保证正确，用调优配置的生命周期、回归体系与性能门禁保证性能，用钉版本、ABI 与构建策略保证交付，用准入关口管理进入与退出。生态：算子随复用程度与接口稳定程度在库之间下沉或上浮，框架以统一的契约兼容不同形态的硬件生态；最后一篇给出的是主张而非源码事实：做决定的时间点不统一，契约、选择协议、树外登记三项统一。详见[「系列的整体主线」](#系列的整体主线)。
[^q1]: 投影 GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 为 64 时，`down_proj`（K = 14336，N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于 H100 的拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 H100 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要把 kernel、参数、地址和形状全部固定：纯 decode 的 batch 每个请求 1 个 token，按请求数补齐后能录整张图；含 prefill 的 batch 每个请求的 Q 长度每步不同，默认用分段捕获，KV 写入和 attention 留在图外；token 数超过最大捕获大小 512（例子里的 8192 token prefill）时不用图。详见本系列[《推理侧算子》](/inference-side-operators.html)。
[^q2]: 输出预分配并作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`），是为了让调用者决定输出放在哪，并让地址在 CUDA Graph 重放时不变；跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）是为了不重算已处理 token 的 K、V；低比特权重格式是为了在带宽受限的 decode 上少读字节，组大小 128 的 4 bit 权重把读权重的下限从 4.48 ms 降到 1.15 ms，代价是权重被重排成选中 kernel 自己的格式；采样是生成的最后一步，训练里没有，它的「对」按分布定义，FlashInfer 的实现只保证统计上等价；可被 CUDA Graph 捕获是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销，要求地址固定、补齐行无副作用、不做主机同步、通信缓冲区预注册。详见本系列[《推理侧算子》](/inference-side-operators.html)。
[^q3]: SwiGLU 一段逐算子执行时存三个 [8192, 14336] 的 bf16 张量：`gate`、`silu(gate)`、`up`，各 224 MiB，一层 672 MiB，32 层在前向刚结束时叠到 21 GiB。编译这一段（torchtitan 默认），`silu(gate)` 改在反向里重算，一层 448 MiB，32 层 14 GiB。再往下省有三类办法。不存、用时重算：连 `w13` 的输出也不存，代价是多算约 18% 的投影 GEMM，并要求这一段能重放。搬到 CPU：走 PCIe，搬的时间约是前向计算的两倍，藏不进去。换格式：要自己写反向，Megatron-LM 用 FP8 存输入，224 MiB，代价是梯度带误差。详见本系列[《训练侧算子》](/training-side-operators.html)。
[^q4]: 换掉的有：两处 RMSNorm 并进后面的线性层（TE 的 `TELayerNormColumnParallelLinear`），attention 换成 TE 的 `TEDotProductAttention`，SwiGLU 与交叉熵换成 Megatron 自己的融合算子，优化器依次尝试 TE、Apex、PyTorch 的实现，重计算从按区域切变成按模块切。没换的是矩阵乘和通信的底层，仍是 cuBLAS 一族与 NCCL。换来归一化与 GEMM 的融合、FP8 训练、自己定保存格式；代价是多一个要对齐版本的库，反向的正确性和状态的恢复要框架自己负责。详见本系列[《训练侧算子》](/training-side-operators.html)。
[^q5]: 契约是一套，kernel 大多是两套。共享的有：同一套 schema 与数学语义（PyTorch v2.14.0 的 `native_functions.yaml` 2585 条定义，训练多用 209 条名字带 `backward` 的定义和 `derivatives.yaml` 的 688 条求导规则），用 PyTorch 原语写的参考实现，编译器的前端与代码生成，cuBLAS 的 GEMM，FlashAttention 一族，NCCL。分叉大多来自两个根源：要不要反向，决定契约形式（返回新张量还是预分配输出）、保存什么、融合边界和验收；M 多大、变不变，决定瓶颈在算力还是带宽（`gate_up` GEMM 训练 2493、decode 62.9，拐点 295）、CUDA Graph 录一张还是一组。推不出的有 KV cache、采样和库来源：前两样来自逐个 token 生成，库来源是各家的分层选择。组织上契约、参考实现与测试共用一套，kernel 按负载分组。详见本系列[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。
[^q6]: 推理表（vLLM v0.35.0，H100，默认 `-O2`，TP=2，融合 pass 已启用且编译区间上界不超过融合上限）：投影的 cuBLAS、logits 汇集的 NCCL 属厂商库（NVIDIA）；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；嵌入的 ATen kernel、Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 都换成 vLLM 自己的 kernel，all-reduce 仍由 FlashInfer 做，只是不再和 RMSNorm 融合；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、激活、损失、优化器都在框架层，投影与通信在厂商层，attention 由框架调 cuDNN 或自带的 FlashAttention；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，SwiGLU 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。详见本系列[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。
[^q7]: 写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收。不写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.35.0 的 `bench_ir_ops.py` 已有各实现的对比和 189 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。详见本系列[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。
[^q8]: 六条逐条：状态耦合，`reshape_and_cache_flash` 的八个参数里六个来自 vLLM 的私有结构（后端定义的 KV 布局、由调度器块号算出并用 -1 表示跳过的 `slot_mapping`、23 种取值的 `kv_cache_dtype`、`Attention` 层的 scale 缓冲区），DeepGEMM `fp8_gemm_nt` 的参数只有激活、权重、各自的 scale 和输出；跨框架复用，KV 写入只有 vLLM 用（SGLang 用自己的 `store_cache`，FlashInfer 的 `append_paged_kv_cache` 两个引擎都不用），DeepGEMM 被 vLLM、SGLang 和 FlashInfer 的 MoE 专家并行后端调用；算法收敛，vLLM 的 KV 存储类型从 v0.10.0 的 5 种变成 v0.35.0 的 23 种，FP8 块量化的契约固定为 1 × 128 激活分组、128 × 128 权重分块；硬件亲和，KV 写入是带宽受限的拷贝，DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 分别编译；发版节奏，KV 写入要跟着新 KV 格式随 vLLM 两周多一版，FP8 GEMM 契约稳定，按提交钉住即可；维护归属，KV 格式的不变量只有 vLLM 能测，DeepGEMM 由 DeepSeek 的仓库维护。所以前者是引擎专属，后者是独立领域库；交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。详见本系列[《算子的放置判据》](/operator-placement-criteria.html)。
[^q9]: FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（DCP 用的 `cp_world_size` 等、attention sink 的 `s_aux`、选 FA2 / FA3 / FA4 的 `fa_version`）、自己的 CMake 构建与安装到 `vllm/vllm_flash_attn` 的包名、PyTorch stable ABI 绑定；v0.35.0 之前一年改了 35 次钉的提交，其中 3 次回滚，分支让它按自己的节奏发版和回滚，代价是与上游同步（最近一次压缩同步 +33942 / −7102 行，分支独有 106 个非合并提交）。DeepGEMM 一开始 vLLM 不改 kernel，钉上游 `nv_dev` 分支上的提交就够，代价是按 Python 版本各构建一份、留在 ABI 白名单上、维护兼容层，这些都忍得住；到 2026-09 上游的 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植，留在原处升不了级、升上去丢功能，vLLM 才在 09-15 改钉自己的分支（正式版加五个提交），10-06 又在分支里把绑定换成一份 abi3。SGLang 更早就维护了换成 TVM FFI 绑定的 `sgl-project/DeepGEMM`。详见本系列[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。
[^q10]: 默认配置下不是 bug。vLLM 默认只承诺容忍度级的一致：`rms_norm` 的 CUDA kernel 按 token 数选线程上限 1024 或 256（hidden 4096 时实际 512 或 256 个线程），Triton attention 在请求少、每个请求的 query 都很短（例如全是 decode）时把 KV 切成 16 段，cuBLAS 按形状选不选 split-K，同一个请求的同一行在不同 batch 里按不同顺序规约，末位不同；两个候选 token 的 logit 足够接近时，贪心解码的 argmax 会翻转，之后的输出全部分叉。vLLM 自己的测试 `test_logprobs_without_batch_invariance_should_fail` 要求默认模式下出现这种差异。差得超出容忍度，或者打开 `VLLM_BATCH_INVARIANT=1` 后仍然不同，才是 bug。详见本系列[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。
[^q11]: 因为关掉 split-K 还不够。Hopper 上 vLLM 把 `CUBLASLT_WORKSPACE_SIZE` 设成 1 KiB、并以 `(False, False)` 关掉低精度规约与 split-K，cuBLASLt 就选不了跨 CTA 规约的算法；但有些形状（例如很窄的 MoE 路由投影）上，cuBLAS 的结果仍会随 batch 变，gpt-oss-20b 的批不变测试因此全部不过（#35404）。所以非量化线性层和 LM head 不经过 ATen，在所有 CUDA 架构上都直接调用 `linear_batch_invariant`，即 Triton 的 persistent matmul：输出 tile 的大小可以按 M 换，沿 K 的块宽和先后固定。Ampere 上连关 split-K 都靠不住，所以把经过 ATen 的 `mm`、`addmm`、`matmul`、`linear` 也一起换掉。两种架构都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`。详见本系列[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。
[^q12]: 结果仍然正确，性能可能变差，几乎没有人会注意到。`get_config_file_name` 用 `get_device_name()` 拼出的文件名在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里都找不到时，`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal! Config file not found at …」的 `warning_once`（每台机器本地编号为 0 的进程打一次），返回空；`try_get_optimal_moe_config` 改用 `get_default_config` 按 M 和 E 的阈值算分块。没有指标、没有异常，JIT 监视器也不管这件事。发现靠读启动日志，或在这块卡上跑基准与别的卡对比；修复是在这块卡上跑 `benchmark_moe.py --tune`，把结果放进 `VLLM_TUNED_CONFIG_FOLDER` 或提交上游。H200 家族是例外：名字里有 `H200` 一段的型号统一读 `NVIDIA_H200` 的文件。详见本系列[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。
[^q13]: 给主力用例设一道性能门禁：在固定机型上跑，和仓库里存的基线比，慢出阈值就让检查失败。要定五件事：基线和代码放在一起、改动走评审；按机型分开存；阈值由同一版本重复运行的波动定，再放宽一些；至少拦慢的一边，快出阈值时提醒换基线；换基线要写原因、由负责人签字。SGLang v1.0.1 在测试里写死界限，例如 Mixtral-8x7B、两块卡的输出吞吐不低于 2660 token/s，单边、每晚跑；Megatron-LM core_v0.21.0 按机型存基线文件，取第 5 到 20 步耗时的中位数，上下 5% 都不通过。vLLM v0.35.0 自己的 CI 里没有这样的检查。门禁只管得到它跑的用例。详见本系列[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html#七性能门禁)。
[^q14]: 两个引擎的 PyPI 元数据各写了一个 `==`（vLLM 0.35.0 是 `flashinfer-python==0.7.6.post1`，SGLang 1.0.1 是 `==0.7.7`；`torch` 也差一个小版本），pip 无解，两者不能装进同一个 Python 环境，也不能在一个进程里同时使用。0.7.7 里的修复只有 SGLang 的用户拿到，vLLM 的用户要等下一次改钉版本；FlashInfer 的 JIT 缓存路径带版本号，两边各编各的（SGLang 还把缓存基准目录挪到 `~/.cache/sglang/`）；FlashInfer 改了接口，先升级的一方先改代码，另一方要到下次改钉版本才发现。按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改它的代码、要用统一的编译设置与架构列表、或需要的改动还没进上游发布的库，代价是构建时间、wheel 体积和 ABI 都由引擎承担，升级要重编整个 wheel。pip 钉版本（FlashInfer）适合接口稳定、自己发版并负责预编译的库，代价是只能跟上游节奏、一个环境只能一个版本。运行时接入（vLLM 的 `vllm.general_plugins` 插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载 kernel）适合只有部分部署需要、引擎不想维护的实现，引擎不必发版，代价是兼容性交给部署者，出错时只表现为能力探测失败、静默回退。详见本系列[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。
[^q15]: 以 vLLM v0.35.0 为准，依次是：一、Day-0：在模型代码里用 PyTorch 原语写出这个计算并跑通，它是语义定义和回退；二、契约：给 kernel 写 schema 并注册，返回张量的要有 Fake 实现，用 `opcheck` 核对；三、接线：在 `CustomOp` 的平台分支、层里的条件函数、编译 pass 三种接法里选一种；四、测试：kernel 按容忍度与参考实现比对，再经过模型的层比一次，并断言真的走到了新 kernel。到这里，默认不选、要显式打开的就是实验状态；五、默认：在目标硬件上量出算子和端到端的收益（贴在 PR 里，不在 CI），由维护者批准，条件函数、平台默认值或优化级别的默认值把它选上，这时才算进入稳定集合。收益清楚、回退现成的 kernel 可以一个 PR 走完，例如 #69135。贯穿例子 `fused_add_rms_norm_static_fp8_quant` 用的是编译 pass：kernel、schema、融合 pass 与测试由 PR #9138 一次带进，它的语义由 pass 里匹配的原语组合给出，启用由 `PassConfig` 的开关决定。进 PyTorch 则要改 `native_functions.yaml`、求导、分解、OpInfo 等十几处，且只有带 `core` 标签才算进入稳定算子集。详见本系列[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)。
[^q16]: 插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退及其黑名单、`torch.distributed` 进程组后端，经 `torch.backends` 组自动加载）；vLLM 的平台类（`PlatformEnum.OOT`、`device_type`、`dispatch_key`、worker、通信类，经 `vllm.platform_plugins` 组发现）；算子实现与默认选择（`register_oot` 登记的 `CustomOp` 与 `PluggableLayer` 子类、`apply_config_platform_defaults` 里定的默认开关、`get_attn_backend_cls` 返回的 attention 后端、`register_linear_kernel` 登记的低比特 kernel，经 `vllm.general_plugins` 组登记）；覆盖矩阵里的缺口与回退定义（哪些格子走参考实现、哪些报错）。不该碰的：层的参考实现、模型代码、调度器与 KV cache 管理、其他平台的平台类。需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。详见本系列[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)。
[^q17]: 分两类。必然的差异是做决定的时间点：绑持久布局的（低比特线性层的 kernel、attention 后端、MoE 的专家实现）最晚在构造或加载时定且只定一次，绑本步属性的（all-reduce、通信与 GEMM 的重叠、采样、MoE 的分块参数）最早到调用时才能定，绑图的形状的融合 pass 在编译时定，什么都不绑的（`CustomOp`、vLLM IR）任选；由时间点带出的四项差异也有理由：有没有兜底、能力检查拆不拆开、没选中的候选要不要常驻、用日志还是计数观测。偶然的差异是同一件事的不同写法：候选怎样登记，能力声明的五种形式，覆盖入口分布在五个配置类、`additional_config` 和环境变量里，选中的结果有的进 info 级的汇总表（线性层、attention、MoE），有的各打一行，有的只在 debug，线性层成功时丢弃拒绝理由而 attention 保留。详见本系列[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html#二现状里的差异必然的与偶然的)。
[^q18]: 那一篇的主张是时间点不统一，三项底座统一。选择点的个数由绑的东西决定，同时绑两种东西的拆成两处。三项底座是：契约（每个算子一份参考语义和判定方式，登记的实现自动进入比对）；选择协议（候选带理由地声明能力，选择方返回含拒绝理由的记录并记到同一处，覆盖入口是按选择点命名的有序名单加禁用名单）；树外登记（加候选、换整个类、换整个模型三种扩展点）。交付方式不统一。头部模型可以绕开选择点，但和长尾模型共用 kernel 与契约测试。这些是设计主张，vLLM v0.35.0 里没有实现，那一篇用一个 CPU 脚本把低比特线性层的候选表按主张改了一遍；它自己列的弱点里排第一的是选择协议落地时容易长成一层新抽象，所以落地第一步只挑三处小改动。详见本系列[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html#八总图与逐项对照)。
