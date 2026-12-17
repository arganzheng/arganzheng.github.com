---
layout: post
title: 算子工程：从一个 kernel 到算子库生态（总纲）
subtitle: "Operator Engineering: From One Kernel to an Operator Library Ecosystem"
date: 2026-09-02
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, Megatron-LM, FlashInfer, AI, AI-Infra]
catalog: true
updated: 2026-12-11
---


> **更新 @2026-12-11**：系列日期按阅读顺序编排；本文引用的 PyTorch v2.14.0、torchtitan v0.3.0 和 SGLang v0.5.19 的公开 Release 均晚于本文日期（上海时间分别为 2026-09-03、2026-09-03 和 2026-09-05）。

## 内容简介

**动手入口**：先做[《C++ 扩展与自定义算子》中的 Python 实现](/pytorch-cpp-extension-and-custom-operators.html#五阶段一python-实现建立契约)，把一个算子注册并跑起来；再做[《系列总结与通关自测》中的 RMSNorm 任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)，在 CPU 上验收两个实现怎样共存、迁移和回滚。真实性能另在目标卡上验收，跨库与跨硬件的例子以推理为主。

《算子工程：从一个 kernel 到算子库生态》是一组共十五篇正文的系列文章，面向**负责训练框架或推理引擎的架构师**，以及带算子团队的技术负责人。它排在 [AI-Infra 学习地图](/ai-infra-learning-roadmap.html)引擎层的最后，系统讲解一个框架里的算子从哪里来、由谁维护、怎样共存、怎样保持正确和快，以及算子库之间怎样协作和演进。

它回答的问题是：

> **vLLM v0.28.0 里，同一个 RMSNorm 有 `native`、`vllm_c`、`oink`、`aiter` 四个实现，由一张优先级表决定用哪个；低比特权重的线性层在 CUDA 上按性能排了 8 个候选；`fused_moe/configs/` 下躺着 330 个按 GPU 型号调好的 JSON；它依赖的 FlashInfer 钉在 0.6.16.post3，同一时期的 SGLang 钉的却是 0.6.18。训练那边，Megatron-LM 的优化器在 Transformer Engine、Apex、PyTorch 三个库之间回退。这样一层东西应该怎样分层、谁来决定一个算子放在哪个库、多个实现怎样选、怎样保证换了实现结果还对、性能不退、包还能装上？[^q0]**

地图上已有的系列把算子当作单个对象讲过一遍：怎样定义和注册一个算子、怎样写一个快的 kernel、怎样把它接进 vLLM。那些系列回答了「一个算子怎么做出来」。这个系列回答「**几百个算子作为一个整体怎么组织、怎么管**」：

| 已有系列讲到哪里 | 本系列打开什么 |
|---|---|
| 《PyTorch 深度实践》：一个自定义算子要定义 schema、注册到 DispatchKey、写 Meta 实现 | 推理引擎在 DispatchKey 之上又做了四套选择机制，因为同一块卡上一个算子常有好几个实现 |
| 《GPU Kernel 工程》：怎样写一个 RMSNorm kernel、用多大的容忍度测它 | 容忍度为什么要按数据类型统一成一张表，RMSNorm 为什么在 float16 上单独放宽到 atol 1e-2 |
| 《大模型推理系统揭秘》：vLLM 有 CustomOp 和平台抽象 | 开 Inductor 时 CustomOp 默认关闭、IR 算子默认走参考实现，这个默认值背后是「手写 kernel 单点快」和「编译器能跨算子融合」之间的取舍 |
| 《大规模训练工程》：激活重计算能省显存 | 一个训练算子要声明自己保存哪些张量、以什么格式保存：Megatron 可以把 SwiGLU 的输入以 FP8 保存，一层省下 224 MiB |
| 《RL 后训练基础设施》：训练器和推理引擎算出的 logprob 本来就不同 | 这个差落在哪些算子上，vLLM 的批不变模式怎样把线性层换成固定规约顺序的 Triton matmul、在 Hopper 上关掉 cuBLAS 的 split-K 来消除它 |

表：已有系列讲到的地方与本系列打开的地方

系列的组织原则来自算子作用范围的大小：**先是一个算子本身，再是一类负载里的一组算子，再是一个框架里的全部算子，最后是多个框架、多家硬件共享的算子库**。十五篇分四部分，作用范围逐部分变大，后一部分用前一部分建立的词汇。

全系列反复回到两组具体场景作为锚点，每一部分都在它们上面验证结论。

### 锚点：一步训练与一步推理

训练侧并列两种做法：用 PyTorch 原生组件训练（torchtitan v0.3.0，Llama 3 8B 的默认配置），和用 Megatron-LM core_v0.18.0 加 Transformer Engine（TE）v2.18 训练。推理侧是 vLLM v0.28.0 在 Hopper 上用 bf16 服务一个 Llama 类 dense 模型，分 prefill 与 decode 两种形状。

各篇的数都按同一个模型算：Llama 3 8B，hidden 4096、32 层、RMSNorm 的 eps 1e-5，一步推理调用 65 次 RMSNorm；手算用同一行玩具输入 `x = [1, 2, 3, 4]`。一步 decode 有几个请求随篇而定，形状要看清楚：[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)用 4 个请求，单看一次调用的形状 `[4, 4096]`；[《推理侧算子》](/inference-side-operators.html)等讲带宽和 kernel 选择的篇用 64 个请求，那里的算术强度、字节数都按 64 算。

| 计算 | PyTorch 原生：torchtitan v0.3.0 | Megatron-LM + TE v2.18 |
|---|---|---|
| 归一化 | `nn.RMSNorm` → ATen 的 `_fused_rms_norm` CUDA kernel；前向多返回一个 `rstd` 留给反向 `_fused_rms_norm_backward` | 两处 RMSNorm 分别并进后面的 QKV 投影与 MLP 第一个线性层，都是 TE 的 `TELayerNormColumnParallelLinear` |
| 投影 | `nn.Linear` → cuBLAS | TE 内部的 GEMM，走 cuBLASLt |
| attention | 默认 FlexAttention：PyTorch 的 `flex_attention` 经 `torch.compile` 生成 Triton kernel；可改用 `flex_flash`（FlexAttention 的 Flash 后端，Hopper 及以后）或 `varlen`；语言模型不再支持 SDPA | TE 的 `TEDotProductAttention` 在 FlashAttention、基于 cuDNN 的 FusedAttention、非融合实现三个后端之间选 |
| MLP 激活 | `F.silu(w1(x)) * w3(x)`：ATen 的逐元素 kernel（默认不开编译；打开后由 Inductor 融合） | Megatron 自己的 `SwiGLUFunction`（Llama 无 bias，入口是 `bias_swiglu_impl`）：前向与手写反向都由 `torch.compile` 融合 |
| 损失 | `F.cross_entropy`（ATen） | Megatron 自己的 `fused_vocab_parallel_cross_entropy` |
| 优化器 | PyTorch 的 `AdamW`，默认用 `fused` 实现 | 依次尝试 TE 的 `FusedAdam`、Apex 的 `FusedAdam`、PyTorch 的 `AdamW`（最后一级没传 `fused`，用默认的 foreach 实现） |
| 通信 | FSDP2 / DTensor 经 `torch.distributed` 调 NCCL | 经 `torch.distributed` 调 NCCL |
| CUDA Graph | 默认打开（`disable_cuda_graphs = False`）：把一个 micro-batch 的前向 + 反向录成一张图，形状不许变 | 默认不用 |

表：一步训练的算子来源：PyTorch 原生与 Megatron-LM + TE

| 计算 | prefill（一批 prompt，每个请求几百到几千个 token） | decode（每个请求一个新 token） |
|---|---|---|
| 投影 | `F.linear` → cuBLAS；行数 M 是本步全部 prompt token 数，算力受限 | 同一个 `F.linear` → cuBLAS；M 只是本步的请求数，带宽受限 |
| 归一化、激活 | 开编译（默认 `-O2`）时由 Inductor 生成的 Triton kernel，TP > 1 时 all-reduce 之后的加残差与 RMSNorm 并进下面那个 FlashInfer kernel；不开编译时调用 vLLM 自己的 CUDA kernel | 同左 |
| KV 写入 | vLLM 自己的 `reshape_and_cache_flash`：写入整个 prompt 的 K、V | 同一个 kernel：每个请求只写一个 token |
| attention | 同一次 `flash_attn_varlen_func` 调用（带 block table 读分页 KV），Q 长；Hopper 上来自 vLLM 维护的 FlashAttention 分支，Blackwell 上优先 FlashInfer | 同左，每个请求的 Q 长度为 1 |
| 张量并行 all-reduce | 开编译、TP > 1、装了 FlashInfer 时，与加残差、RMSNorm 一起融成 FlashInfer 的 `allreduce_fusion`（H100 两卡上限 64 MiB，即 8192 个 token）；不开编译时消息超过 custom all-reduce 的 8 MiB 上限，先试 PyTorch 对称内存，不可用再走 NCCL | 开编译时同一个融合 kernel；不开编译时消息小，走 vLLM 自己的 custom all-reduce |
| logits 与采样 | 只对每个请求的最后一个 token 算 logits，张量并行时按词表切分再 all-gather；采样在这一批有 top-k / top-p、没有贪心请求、没有显式 seed 时用 FlashInfer 的 kernel，否则用 vLLM 的 Triton kernel | 每个请求一行 logits；采样同左 |
| CUDA Graph | 含 prefill 的 batch 在 512 个 token 以内分段捕获，KV 写入与 attention 留在图外；超过 512（`max_cudagraph_capture_size` 的默认上限）不用图 | 纯 decode 的 batch 捕获整图 |

表：一步推理的算子来源：prefill 与 decode（vLLM v0.28.0）

**说明**：

1. **两种训练做法是两种分层策略**：PyTorch 原生几乎全部用框架与编译器这一层的算子（ATen、FlexAttention、Inductor、PyTorch 自带的融合优化器）；Megatron-LM 把归一化、投影、attention、优化器交给 TE 这个独立的领域库，再加上自己的融合算子。
2. **prefill 与 decode 用的库几乎一样，差在形状**：vLLM v1 把两者放进同一个 batch、同一次 attention 调用里算；差的是 GEMM 的 M、attention 的 Q 长度、all-reduce 的消息大小，以及由形状决定的选择（融不融进 FlashInfer、custom all-reduce 还是对称内存或 NCCL，整图、分段还是不用 CUDA Graph）。
3. **每一处都有「同一个计算、多个来源、运行时选择」**：torchtitan 按配置在 FlexAttention 与 varlen 之间选，TE 在三个 attention 后端之间选，vLLM 按 GPU 型号选 attention 后端、按编译开关、卡数和消息大小选 all-reduce、按编译开关选归一化的实现，Megatron 的优化器按安装情况三级回退。这是第三部分讲治理的起点。

源码阅读的主对象是 vLLM v0.28.0。选它不是因为它唯一，而是因为它把「同一个算子多个实现」这件事做得最显式：CustomOp、`vllm.ir` 的 provider 与优先级、低比特线性层的实现表、外部项目的构建方式都在一个仓库里，可以逐行读到。训练侧用 torchtitan 和 Megatron-LM 两个对象，是因为两者正好代表两种分层策略，只看一个得不出对照。SGLang v0.5.19 和 FlashInfer v0.6.18 作为对照出现在讲依赖与生态的几篇里。


## 缩写

{% include glossary-table.html series="operator-engineering" %}


## 为什么写这个系列？

### 前面的系列讲到单个 kernel 为止

地图上和算子有关的内容已经很多，但都停在「一个 kernel」或「一个框架」的粒度上：怎样定义和注册一个算子、怎样写一个快的 kernel、怎样把它接进 vLLM。这些系列合起来给出了所有机制，但有三处只能给结论、给不出体系：

1. **多实现怎样共存**。[《GPU Kernel 工程（10）：剖析、测试与贡献》](/kernel-profiling-testing-and-contribution.html)讲了一个 kernel 怎样接进 vLLM，[《大模型推理系统揭秘（12）：硬件解耦》](/hardware-abstraction-and-portability.html)讲了 Platform 与 Attention Backend 的选择，但没有把 CustomOp、`vllm.ir`、低比特线性层的实现表、attention 后端四套并存的选择机制放在一起比较，也没有讲一个好的选择层要满足什么条件。
2. **正确与性能怎样持续地保证**。容忍度、确定性、批不变、调优配置、性能回归各在不同的系列里出现过一次，没有作为一个体系讲：谁定标准、谁签字、换了实现之后哪些缓存和 CUDA Graph 要失效。
3. **算子库之间的关系**。没有一篇讲过 FlashInfer、TE、DeepGEMM 这类独立算子库在生态里的位置，引擎什么时候该把外部实现 fork 回来，两个引擎依赖同一个库的不同版本意味着什么。

### 算子分散在很多个库里

只看 vLLM v0.28.0 一个仓库：

- 它从源码构建 8 个外部项目（`cmake/external_projects/`）：5 个来自 vLLM 自己的组织（FlashAttention、FlashMLA 等的分支），3 个按 commit 直接钉上游（DeepGEMM、QuTLASS、Triton 的 `triton_kernels`）；
- 它通过 pip 依赖 FlashInfer，`requirements/cuda.txt` 把版本钉在 0.6.16.post3；同一时期的 SGLang v0.5.19 钉的是 0.6.18，两个引擎依赖同一个库的不同版本；
- 它自己的 C++ / CUDA 算子注册在 `_C`、`_moe_C`、`_C_cache_ops`、`_C_custom_ar` 等多个命名空间里；
- 同一块卡上，一个算子常有好几个实现：低比特权重线性层在 CUDA 上有 8 个候选（`CutlassW4A8`、`Machete`、`AllSpark`、`Marlin`、`Conch`、`Exllama`、`TritonW4A16`、`Humming`），各自只支持一部分（权重类型、激活类型、group size、有没有 zero point）组合，谁更快取决于形状和 GPU 型号；RMSNorm 在 `vllm/ir` 下有 `native`、`vllm_c`、`oink`、`aiter` 四个实现，开不开编译默认用的不是同一个；
- `fused_moe/configs/` 下有 330 个 JSON 调优文件，每个对应一组（专家数、中间维度、GPU 型号、量化方式、块形状）。

训练框架里，一个算子在一个设备上通常只有一个实现：PyTorch 的 Dispatcher 按张量的 DispatchKey 查表，CUDA 张量就走 CUDA kernel，剩下的选择交给 cuBLAS 内部的启发式。**DispatchKey 只能回答「这是什么张量」，回答不了「这次用哪个实现最好」**，所以推理引擎在它上面又叠了一层按策略选择的机制，这一层设计得好不好，决定了换一块卡、加一种量化格式时要改多少代码。

训练侧的算子也不只来自 PyTorch：Megatron-LM core_v0.18.0 的 `megatron/core/fusions/` 下有 11 个融合算子文件，`megatron/core` 里另有 33 个文件导入 Transformer Engine，优化器在 TE、Apex、PyTorch 三个库之间回退。新模型、新硬件、新精度格式每来一次，变化都先落在这一层，而且同时落在好几个库里。

> [!NOTE] Java 经验参照：JDBC 驱动与依赖仲裁
>
> 后端工程师对「一份接口、多个实现、运行时挑一个」并不陌生。`java.sql.Driver` 是契约，各家数据库的驱动是实现，`DriverManager.getConnection` 按注册顺序逐个问驱动 `acceptsURL`，用第一个接受的——这和 vLLM 的 `choose_mp_linear_kernel` 按优先级逐个调用 `can_implement`、用第一个能做的，是同一个结构。依赖也一样：两个模块要同一个库的不同版本，Maven 要做依赖仲裁。
>
> 不成立的地方有两处。第一，JDBC 驱动之间没有「参考实现」和「容忍度」：一个驱动返回的结果要么对要么错，而两个 RMSNorm kernel 的输出本来就差几个 ulp，「对」要用一张按数据类型分档的容忍度表来定义。第二，Java 可以用 shading 把冲突的依赖改包名各带一份；Python 的原生扩展要这样做，得像 vLLM 对 FlashAttention 那样把源码编进自己的 wheel、改写导入路径。直接从 pip 装的依赖做不到：同一个环境里只能装一个版本的 FlashInfer，vLLM 和 SGLang 钉的版本不同，就不能装进同一个环境。

### 高阶问题需要一个独立的地方回答

架构评审和面试里常被问到的问题，都要横跨好几个机制系列才能回答：

1. 训练和推理的算子是不是分开的？有什么区别？
2. 算子库分几层？一个新算子该放进引擎、独立的算子库、编译器，还是硬件厂商的库？
3. 同一个算子有多个实现时，由谁、按什么来选？
4. 新硬件进来，适配工作落在哪一层？
5. 外部 kernel 库引进来之后，版本和性能回归由谁负责？
6. 推理结果和训练结果对不上，是 bug 还是可以接受的误差？

每个问题的答案都是「看情况」，本系列要做的是把「看什么情况」讲成可以检查的判据。

**一个算子放在哪个库，比它怎么写更难决定。** 一步 decode 里的算子来自至少六个地方：cuBLAS、vLLM 维护的 FlashAttention 分支、FlashInfer、vLLM 自己的 `csrc`、Inductor 生成的 Triton kernel、NCCL。一个新写的融合 kernel 是留在引擎里、贡献给 FlashInfer、交给编译器生成，还是推给硬件厂商，决定了它被多少个框架复用、多久能随版本发出去、出了问题谁来修。这类决定没有现成的判据，各家框架的做法是在一次次事故和重构里形成的。本系列用六条判据来回答它：与引擎私有状态的耦合、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属。

**训练和推理的算子，契约统一、实现分离。** 同一个 SwiGLU，Megatron-LM 写成一个 `torch.autograd.Function`（Llama 无 bias，用的是 `SwiGLUFunction`）：前向把输入存进 `ctx.save_for_backward`（可以先转成 FP8 再存），反向是手写的 `swiglu_back`。vLLM 写成 `silu_and_mul(Tensor! result, Tensor input) -> ()`：输出由调用者预先分配，没有反向，不保存任何东西。分叉的根源是形状：GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近行数 M。训练一个 micro-batch 有 8192 个 token，`gate_up` 投影是 2493，远高于 H100 的拐点 295，在算力屋顶上；decode 一步只有几十个请求，batch 64 时约 63，远低于 295，在带宽屋顶下。要说清分离在哪几处、为什么，需要把两类负载各自讲透再对照。

[「最终目标」](#最终目标)一节列出了读完后能回答的问题与对应的篇目。

### 现有材料的断层

现有的几类材料各缺一块：

- **论文**讲单个 kernel 的算法（FlashAttention、Marlin、FlashInfer 的论文），不讲它进了框架之后怎样和其他实现共存；
- **框架文档**讲怎样注册一个自定义算子（`torch.library`、vLLM 的贡献指南），不讲一个算子该不该写成自定义算子、该放进哪个仓库；
- **博客与教程**讲怎样写一个快的 CUDA / Triton kernel，止步于单个 kernel 的性能；
- **一线经验**散落在 PR 描述、issue 和源码注释里：vLLM 的 `TODO(luka/TJ) remove env vars completely`、`CustomOp.maybe_compile` 里「不透明的自定义算子仍应尽可能拆开」的提醒，说的都是算子层的架构问题，但没有人把它们整理成判据。

本系列想填补的是从「能写一个快的 kernel、能把它注册进框架」到「能为一个训练或推理框架设计算子层，并在评审里回答算子该放哪、怎样选、怎样保证正确与性能」之间的那段路。


## 适合哪些读者？

### 负责推理引擎、被多实现和多版本困扰的架构师

你的引擎里一个算子有好几个实现，选择逻辑散落在模型文件、环境变量和 kernel 的 launch 函数里；有人问「线上这个请求到底跑了哪个 attention kernel」，要翻三个地方才答得上来；升级一次 FlashInfer 要排查一周。第一部分讲清一个算子应该由哪几部分组成，[《推理侧算子》](#4-推理侧算子)给出一步 decode 的逐算子来源，第三部分是为你准备的。

### 负责训练框架、在原生 PyTorch 与领域库之间做选择的架构师

你在决定新框架用 PyTorch 原生组件（像 torchtitan）还是依赖 TE 这样的领域库（像 Megatron-LM），要不要自己写融合算子，FP8 训练用谁的配方；或者 RL 团队报告训练器和 rollout 算出的 logprob 对不上，问你是不是 bug。重点读[《训练侧算子》](#5-训练侧算子)、[《训练算子与推理算子的对比》](#6-训练算子与推理算子的对比)和[《数值契约与训推一致》](#10-数值契约与训推一致)。

### 带算子团队的技术负责人

你的团队写了一个比现有实现快 30% 的融合 kernel，要决定把它留在引擎里还是贡献给独立库；框架团队要你承诺性能，你要决定这个承诺写在哪一层、用什么基准验收；团队想再引入一种 kernel 语言。重点读[《算子的实现路线》](#2-算子的实现路线)和第三部分的《算子库的分层与归属》《算子的放置判据》《算子的准入与生命周期》。

### 把一块新硬件接进框架的工程师

你要把一块新加速卡接进 PyTorch 和 vLLM：算子覆盖要做到什么程度才能跑起一个模型，缺的算子怎样回退，哪些代码放进插件、哪些绝不能碰框架核心，硬件厂商自己的算子库覆盖到哪一层时框架该怎样对接。重点读[《一个算子从需求到交付》](#1-一个算子从需求到交付)、[《多实现的选择与回退》](#9-多实现的选择与回退)和第四部分。


## 系列的整体主线

组织轴是**一个算子的作用范围从小到大**：先是一个算子本身，再是一类负载里的一组算子，再是一个框架里的全部算子，最后是多个框架、多家硬件共享的算子库生态。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：本系列主线：从单个算子到两类负载，再到算子治理与生态
flowchart TB
    subgraph P1["第一部分：单个算子——一个算子怎样做出来"]
        direction TB
        N01["<b>01《一个算子从需求到交付》</b><br/>• 先做成 PyTorch 算子：schema、DispatchKey、交付<br/>• 再加一层 IR 算子：契约、实现、测试"]
        N02["<b>02《算子的实现路线》</b><br/>• 原语组合、编译器生成、图上替换、手写<br/>• 手写的技术栈：CUTLASS、Triton、TileLang 等"]
        N02R["<b>03《算子的运行与排障》</b><br/>• 一次调用怎样选到实现：优先级表、编译器接口<br/>• 融合 pass、不透明算子的代价、CUDA Graph<br/>• 按四类症状排障"]
        N01 -- "同一个契约有几种实现方式" --> N02
        N02 -- "发出去以后怎样运行" --> N02R
    end
    subgraph P2["第二部分：两类负载——训练与推理各需要什么算子"]
        direction TB
        N03["<b>04《推理侧算子》</b><br/>• prefill 与 decode 的逐算子来源<br/>• KV 写入、低比特格式、采样、CUDA Graph"]
        N04["<b>05《训练侧算子》</b><br/>• PyTorch 原生与 Megatron-LM 的逐算子来源<br/>• 反向与保存激活、重计算、优化器、FP8 状态"]
        N05["<b>06《训练算子与推理算子的对比》</b><br/>• 契约统一、实现分离<br/>• 分叉的根源是形状：M 决定算力受限还是带宽受限"]
        N03 --> N05
        N04 --> N05
    end
    subgraph P3["第三部分：算子治理——几百个算子怎样管"]
        direction TB
        N06["<b>07《算子库的分层与归属》</b><br/>• 四层，各层的维护者与发版节奏<br/>• 团队之间的契约签在哪一层"]
        N07["<b>08《算子的放置判据》</b><br/>• 六条判据<br/>• 用真实算子逐个判定"]
        N08["<b>09《多实现的选择与回退》</b><br/>• 粒度的折中<br/>• 优先级、能力声明、回退"]
        N09["<b>10《数值契约与训推一致》</b><br/>• 一直正确<br/>• 容忍度、确定性、批不变"]
        N10["<b>11《调优配置与性能回归》</b><br/>• 一直快<br/>• 调优配置、回归体系"]
        N11["<b>12《依赖、构建与交付》</b><br/>• 能交付<br/>• 钉版本、JIT / AOT、ABI"]
        N12["<b>13《算子的准入与生命周期》</b><br/>• 把各篇的关口串成一个算子从进入到退出的全过程"]
        N06 -- "分层之后，逐个算子定归属" --> N07
        N07 -- "同一处的多个实现怎样共存" --> N08
        N08 --> N09
        N08 --> N10
        N08 --> N11
        N09 --> N12
        N10 --> N12
        N11 --> N12
    end
    subgraph P4["第四部分：生态——库与库、厂商与社区之间"]
        direction TB
        N13["<b>14《算子在库之间的流动》</b><br/>• 下沉、上浮、跨引擎复用"]
        N14["<b>15《多硬件生态的形态与兼容》</b><br/>• 各层由谁提供，框架怎样同时兼容"]
        N13 -- "从库与库之间，到硬件与硬件之间" --> N14
    end
    N02 -- "用这些词汇看推理" --> N03
    N02 -- "用这些词汇看训练" --> N04
    N05 -- "用具体算子检验治理的判据" --> N06
    N12 -- "从一个框架到整个生态" --> N13
    classDef one fill:#f5f5f5,stroke:#616161;
    classDef two fill:#e3f2fd,stroke:#1565c0;
    classDef gov fill:#fff8e1,stroke:#f9a825;
    classDef eco fill:#e8f5e9,stroke:#2e7d32;
    class N01,N02 one;
    class N03,N04,N05 two;
    class N06,N07,N08,N09,N10,N11,N12 gov;
    class N13,N14 eco;
```

**说明**：

1. **第一部分建立词汇**：契约、实现、注册、分发、参考语义、容忍度，以及原语组合、编译器生成、模式替换、手写四条实现路线。后面每一篇都用这些词。
2. **第二部分建立事实**：锚点场景里每个算子的真实来源与契约。推理与训练各一篇，再一篇对照，对照时两边的事实都已讲过。
3. **第三部分是全系列的重心**：《算子库的分层与归属》《算子的放置判据》讲「放在哪、归谁」，《多实现的选择与回退》讲「同一处的多个实现怎样共存」，接下来三篇分别讲正确、性能、交付三类持续性的保证（它们由不同的人负责、按不同的节奏变化，所以分开），《算子的准入与生命周期》把前面的关口串成一个算子从进入到退出的全过程。
4. **第四部分把视角拉到生态**：算子在库与库之间怎样流动，不同硬件生态怎样共存。

| 部分 | 篇 | 这一部分回答什么 |
|---|---|---|
| 一、单个算子 | 01 一个算子从需求到交付<br/>02 算子的实现路线<br/>03 算子的运行与排障 | 一个算子怎样从需求做到交付，有哪几条实现路线，上线后怎样选到实现、出问题怎样查 |
| 二、两类负载 | 04 推理侧算子<br/>05 训练侧算子<br/>06 训练算子与推理算子的对比 | 推理与训练分别需要哪些算子、来自哪些库、各有什么特有的契约；两者共享什么、在哪里分叉 |
| 三、算子治理 | 07 算子库的分层与归属<br/>08 算子的放置判据<br/>09 多实现的选择与回退<br/>10 数值契约与训推一致<br/>11 调优配置与性能回归<br/>12 依赖、构建与交付<br/>13 算子的准入与生命周期 | 放在哪、归谁、多个实现怎样共存，怎样保证正确、快、能交付，怎样进入和退出 |
| 四、生态 | 14 算子在库之间的流动<br/>15 多硬件生态的形态与兼容 | 算子库之间、硬件厂商与社区之间怎样协作和演进 |

表：十五篇正文分属的四部分

贯穿全系列有三条线索：

| 线索 | 从《一个算子从需求到交付》到《多硬件生态的形态与兼容》 |
|---|---|
| 锚点线 | 一步训练与一步推理的两张来源表，每篇在上面加一层：先看每个算子的契约，再看它属于哪一层库、为什么在那里、换实现时什么会失效，最后看换一家硬件时每一格由谁提供 |
| RMSNorm 线 | 同一个 RMSNorm：《一个算子从需求到交付》里拆出它的契约与四个 provider，《算子的实现路线》里看开编译时为什么默认走参考实现，《数值契约与训推一致》里看它在 float16 上单独放宽的容忍度，《多硬件生态的形态与兼容》里看 ROCm 平台怎样把 AITER 的实现排进优先级 |
| 判据线 | 每一个决定（拆多细、放哪层、谁先谁后、承诺到哪一级一致性）在第一部分提出问题，在第二部分找到具体算子，在第三部分给出判据，在第四部分看它在生态尺度上是否还成立 |

表：贯穿系列的三条线索


## 一步跑起来时，和算子有关的东西各活多久

除了「属于哪一层」，这个系列还有一条轴：**每一样东西活多久**。和算子有关的东西寿命差得很远：有的只活一步，有的跨步、跨迭代，有的落在磁盘上跨进程复用，有的写在仓库里跨版本。训练与推理的差别、治理要管的对象，都能在这张表上看到。

| 东西 | 谁产出它 | 存在哪里 | 活多久 | 哪一篇讲 |
|---|---|---|---|---|
| 保存给反向的张量（`save_for_backward` 的输入、RMSNorm 的 `rstd`） | 训练的前向 | 显存；Megatron 可以 FP8 保存、可以卸载到 CPU | 一步之内，从前向留到反向就作废 | 《训练侧算子》 |
| KV cache | 推理每一步的 `reshape_and_cache_flash` | 显存里的分页块 | 跨步，一个请求结束才释放 | 《推理侧算子》 |
| FP8 的 scale 与 amax 历史 | TE 的 delayed scaling | TE 模块的状态，经 `get_extra_state` 进 checkpoint | 跨迭代，随 checkpoint 跨任务 | 《训练侧算子》 |
| 优化器状态（Adam 的一阶、二阶矩） | 融合优化器 | 显存，可分片 | 整个训练，随 checkpoint 跨任务 | 《训练侧算子》 |
| 算子注册表（schema 与各分发键上的实现） | 导入扩展库时静态注册（`TORCH_LIBRARY`、`STABLE_TORCH_LIBRARY`） | 进程内的 Dispatcher | 进程 | 《一个算子从需求到交付》 |
| 选择结果（`CustomOp` 选中的 forward、IR 优先级表、低比特线性层选中的实现） | 层构造、worker 启动、模型加载 | 对象属性、`IrOp` 的优先级列表 | 进程；开编译时还被固化进编译产物 | 《算子的运行与排障》《多实现的选择与回退》 |
| CUDA Graph | vLLM 启动时按 51 个 token 数各捕获一张；torchtitan 训练时把一个 micro-batch 的前向 + 反向录成一张 | 显存 | 进程；kernel 与参数被录进图里，换实现要重新捕获 | 《推理侧算子》《训练算子与推理算子的对比》 |
| 编译产物（Inductor 生成的 kernel、vLLM 的编译缓存） | `torch.compile` 与 vLLM 的编译 pass | 磁盘；vLLM 的缓存键含 IR 优先级与每个实现源文件的哈希 | 跨进程，直到缓存键变化 | 《算子的实现路线》 |
| JIT 编译的 kernel | FlashInfer 等库在首次调用时编译 | 磁盘（FlashInfer 默认在 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`，H100 上架构是 `90a`） | 跨进程，直到库版本或参数组合变化 | 《依赖、构建与交付》 |
| 二进制扩展库（vLLM 的 `_C_stable_libtorch` 等） | 构建 | wheel 包 | 一个发布版本 | 《依赖、构建与交付》 |
| 调优配置（vLLM `fused_moe/configs/` 下的 330 个 JSON） | 离线调优脚本 | 仓库文件 | 跨版本；文件里没有 kernel 的版本（61 个文件带的 `triton_version` 加载时被丢掉、不比较），kernel 改了，旧配置照样被加载，不报错也不告警 | 《调优配置与性能回归》 |
| 参考实现、容忍度、测试用例 | 算子作者 | 仓库 | 永久，算子的语义只写在这里 | 《一个算子从需求到交付》《数值契约与训推一致》 |

表：和算子有关的东西、存放位置与寿命

**结论**：

1. **训练与推理的状态在不同的时间尺度上**：训练算子要在一步之内把张量从前向留到反向，FP8 的 scale 还要跨迭代保留；推理算子不留任何东西给反向，但 KV cache 要跨步留到请求结束。这是两类算子契约分叉的一个来源。
2. **选择结果会被固化**：开编译时，选中的实现被替换进计算图、写进编译缓存；捕获 CUDA Graph 时，kernel 和它的参数被录进图里。换实现或改优先级之后，缓存要能失效、图要重新捕获，否则改动不会生效。vLLM 把实现源文件的哈希算进缓存键，就是为了这件事。
3. **治理管的是活得比进程长的那几行**：JIT 缓存、二进制、调优配置、参考实现与测试跨版本存在，必须有人负责它们的生成、失效与升级。其中调优配置最危险：kernel 改了，旧配置不会报错，只会悄悄变慢。


## 章节结构与分章导读

### 1. 一个算子从需求到交付

这一篇建立全系列的词汇，不涉及任何具体负载。它以 vLLM v0.28.0 的 RMSNorm 为例，按开发的先后步骤走一遍：先把它做成一个普通的 PyTorch 算子，再看只有这一层为什么不够，vLLM 怎样在上面加一层 IR 算子：设计契约，写实现并注册，测试；最后把两层交出的东西放在一起对照。**写一个算子，除了 kernel 还要交出什么？**

这一篇会讨论：

- 需求：RMSNorm 用四个数手算一遍；两种乘法顺序都符合公式，结果差 bf16 的一格；atol 与 rtol 怎样定义「算对」；
- PyTorch 算子：`_C::rms_norm` 的 schema、DispatchKey 与 Dispatcher、Fake 实现、`opcheck`、`STABLE_TORCH_LIBRARY` 与 stable ABI，这一层各推理引擎通用；
- 为什么不够：一个键只挂一个实现；按平台分方法（vLLM 的 `CustomOp`、SGLang `RMSNorm` 的 `forward_cuda`）把方法体里的选择写成 `if`；编译器既要能拆开的原语，又要能整体替换的节点，这些让 vLLM 把它做成 IR 算子；
- 契约：可执行的参考语义（`vllm/ir/ops/layernorm.py` 里那段在 fp32 里算平方均值的 Python 代码）；按数据类型的容忍度；由签名推出的 schema（`Tensor!` 表示原地修改）；原地修改的重载；输入生成器；
- 实现：`native`、`vllm_c`、`oink`、`aiter` 四个 provider，各自用 `supported` 声明平台、用 `supports_args` 声明参数；一个新 provider 依次过注册、装表、选择、测试四关，签名与参考实现不一致时在注册这一关当场报错；
- 测试：输入生成器加容忍度表，让任何新 provider 自动与参考实现比对；
- PyTorch 里的同一套：`native_functions.yaml` 的 2585 个 schema 条目、`derivatives.yaml` 的求导规则，训练侧的契约为反向多交一个输出。

核心问题是：

> **给 vLLM v0.28.0 加一个 RMSNorm 算子，要交出哪几样东西、各写在哪个文件里？[^q1] 一个新 provider 的签名比参考实现多了一个带默认值的参数，会在什么时候、以什么方式失败？[^q2]**

实践：在笔记本 CPU 上用 `torch.library.custom_op` 定义一个 `scaled_add`，给它注册参考实现与 Fake 实现，跑 `torch.library.opcheck`；再读 `vllm/ir/op.py` 的 `IrOpImpl.__init__` 里的 schema 校验。

### 2. 算子的实现路线

上一篇讲清了契约，这一篇讲同一个契约有几种完全不同的实现方式，以及手写与编译器怎样分工。**一个算子该写成原语组合交给编译器，还是手写一个 kernel？**

这一篇会讨论：

- 四条路线：PyTorch 原语组合（`F.silu(x) * y`）、编译器从原语生成（Inductor 生成 Triton）、在图上按模式替换成手写 kernel（vLLM `compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，其中 7 个只在 ROCm 上用，如 `rms_quant_fusion`、`allreduce_rms_fusion`）、直接手写；
- vLLM 的默认值：开 Inductor 时 `CustomOp` 默认关闭、IR 算子的默认优先级只有 `["native"]`，让编译器把 RMSNorm 和前后的加残差、量化融成一个 kernel；不开编译时默认 `["vllm_c", "native"]`，手写 kernel 排第一；例外是块量化 FP8 权重：H100 上手写的分组量化更快，vLLM 自动打开 `quant_fp8`，再由 `RMSNormQuantFusionPass` 把断开的融合接回去；
- 手写的技术栈：vLLM v0.28.0 用到六种——CUDA C++、CUTLASS / CuTe、CuTe DSL（`kernels/linear/cute_dsl/` 下的 skinny GEMM）、Triton、TileLang（DeepSeek V4 的 mHC）、Helion（7 个算子，只在测试里调用）；硬件厂商的 kernel 语言只间接出现（ROCm 的 AITER 里有 Gluon 与汇编实现）；各自换来什么、锁定什么。

核心问题是：

> **同一个 RMSNorm，vLLM 开 Inductor 时默认用参考实现，不开时默认用手写 kernel，为什么？[^q3] 一个算子团队应该押注哪几种 kernel 技术栈？[^q4]**

实践：读 `vllm/platforms/cuda.py` 的 `get_default_ir_op_priority` 与 `vllm/compilation/passes/fusion/rms_quant_fusion.py`；在 CPU 上用 Inductor 编译同一段「加残差 + RMSNorm + 量化」两次，一次全用原语、一次把加残差和 RMSNorm 包成不透明的自定义算子，比较各生成几个 kernel。

### 3. 算子的运行与排障

前两篇讲开发，这一篇讲算子发出去以后：模型里那一行 RMSNorm 怎样落到某一个实现上，结果不对或者变慢时先查哪里。**线上这一次调用到底跑了哪个实现？**

这一篇会讨论：

- 一次调用的全过程：不开编译时经过 `CustomOp`、IR 算子、`vllm_c` provider、PyTorch 的 Dispatcher 到 CUDA kernel；开编译时 IR 算子成为图里的一个节点，由 `VllmIRLoweringPass` 换成选中的实现，再由 Inductor 融合；
- 选择：一次调用上的四个选择点里，按可配置策略选的只有 vLLM 的优先级表；PyTorch 按 DispatchKey 分发，一个键上只挂一个实现，替代不了它；装表时过滤掉平台不支持的，表尾保证有一个什么参数都接的实现；
- 与编译器的接口：Fake 实现让 `torch.compile` 能推形状而不断图；lowering pass 在编译时用 Fake 张量调用同一个 `dispatch`；优先级表和 provider 源文件的哈希进编译缓存键；
- 融合 pass：vLLM `compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，补 Inductor 做不到的三类融合（不透明的手写算子、通信、引擎私有状态），在 lowering 之前匹配 IR 节点；
- 不透明算子的代价：`torch.ops._C.rms_norm` 对 Inductor 是一个外部调用，跨算子融合在这里断开；
- 与 CUDA Graph 的配合：默认（`FULL_AND_PIECEWISE`）对纯 decode 的 batch 捕获整图，对含 prefill 的 batch 在 attention 处分段捕获，超过 512 个 token 的 batch 不用图；分段发生在 Inductor 编译之前，融合只能在段内做；
- 排障：四个定位手段（debug 日志、`selected_impls`、`--ir-op-priority`、`--enforce-eager`）和四类症状（进程起不来、选错实现或悄悄回退、数值对不上、变慢），每类该在哪一层修；
- **Java 经验参照**：契约加多实现加按顺序挑选，和 JDBC 的 `Driver` / `DriverManager` 是同一个结构；不同在于算子的「对」要靠容忍度定义。

核心问题是：

> **vLLM v0.28.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？[^q5] 线上的 RMSNorm 结果不对或者变慢了，按什么顺序查？[^q6]**

实践：读 `vllm/ir/op.py` 的 `IrOp.dispatch` 与 `_filter_priority_impls`；对照 `docs/design/vllm_ir.md` 的 Debugging and Observability 一节，说出四类症状各看哪条日志。

### 4. 推理侧算子

以 vLLM v0.28.0 服务一个 Llama 类 dense 模型为对象，列出一步 prefill 与一步 decode 用到的全部算子、来源，以及推理特有的契约。**推理算子比「一个前向 kernel」多出什么？**

这一篇会讨论：

- 一层 decoder 的算子序列与每个算子最终调用的 kernel，开编译与不开编译两条路径分开列；
- prefill 与 decode 用的库几乎一样，差在形状：投影 GEMM 的 M 从几千变成几十，以 `down_proj`（$$K = 14336$$，$$N = 4096$$，bf16）为例算术强度从 2294 降到 63，从算力屋顶掉到带宽屋顶下；两卡 all-reduce 的消息从 64 MiB 变成 512 KiB，不开编译时由此在 custom all-reduce、PyTorch 对称内存、NCCL 之间换（默认开编译时两步都融进 FlashInfer 的 `allreduce_fusion`）；logits 只对每个请求的最后一个 token 计算；
- attention 的几种实现：Hopper 上优先 `FLASH_ATTN`、Blackwell 上优先 `FLASHINFER`，两者都带 block table 直接读分页 KV；新 token 的 K、V 由 `reshape_and_cache_flash` 按每步算出的 `slot_mapping` 写入；
- 推理特有的五类契约：
  - 输出预分配、作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`）；
  - 跨步的持久状态（`reshape_and_cache` 原地写 `Tensor! key_cache`）；
  - 低比特权重格式：`kernels/linear/` 下按格式分出 mixed precision、scaled mm、MXFP4、MXFP6、MXFP8、NVFP4 六个家族；
  - 采样：这一批有 top-k / top-p、没有贪心请求、没有显式 seed 时用 FlashInfer 的 kernel，它只保证统计上等价，否则用 vLLM 的 Triton kernel；
  - 能被 CUDA Graph 捕获：地址固定、补齐行无副作用、不做主机同步、通信缓冲区预先注册。

核心问题是：

> **一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？[^q7] 推理算子比前向 kernel 多出的五类契约，各是为了什么？[^q8]**

实践：这一篇没有配套脚本。读 `vllm/v1/attention/backends/flash_attn.py` 的 `forward`，找出 prefill 与 decode 共用的那次 `flash_attn_varlen_func`；读 `vllm/distributed/device_communicators/cuda_communicator.py` 的 `all_reduce` 与 `custom_all_reduce.py` 的 `should_custom_ar`，算一个 decode 步与一个 8K token prefill 的 all-reduce 消息各多大、各走哪个实现。

### 5. 训练侧算子

以两种做法训练同一类模型为对象：PyTorch 原生（torchtitan v0.3.0）与 Megatron-LM core_v0.18.0 加 TE v2.18。**训练算子比「一个前向 kernel」多出什么，两种做法的分层有什么不同？**

这一篇会讨论：

- 一步训练的逐算子来源，两种做法对照：PyTorch 原生几乎全部来自 ATen、FlexAttention、Inductor 与 PyTorch 自带的融合优化器；Megatron-LM 来自 TE、FlashAttention 与 cuDNN、自己的融合算子、Apex；
- 每个前向都带着反向：PyTorch 的 `derivatives.yaml` 有 688 条求导规则，`_fused_rms_norm` 前向多返回一个 `rstd` 由 `_fused_rms_norm_backward` 使用；Megatron 的 `SwiGLUFunction` 手写反向；
- 保存什么、以什么格式保存：Llama 3 8B、seq 8192 时，SwiGLU 的输入一层是 448 MiB（bf16），32 层 14 GiB；Megatron 的 `fp8_input_store` 把它减半；卸载到 CPU 由 TE 完成，v2.18 默认的卸载实现拦截一层里不少于 256K 个元素的 GPU 张量，`SwiGLUFunction` 的 `cpu_offload_input` 标记只在旧版实现（`NVTE_CPU_OFFLOAD_V1=1`）里被读取；
- 与重计算的配合：被重算的算子必须能重放，随机算子要从 RNG 状态跟踪器取随机数（Megatron 默认 `CudaRNGStatesTracker`，`--te-rng-tracker` 或开 CUDA Graph 时换成 `TECudaRNGStatesTracker`），FP8 的 scale 在两遍之间也要暂存、恢复；
- 融合优化器：一次 kernel 更新多个参数张量；Megatron 按安装情况在 TE、Apex、PyTorch 之间三级回退，退到最后一级时没传 `fused`，用的是 foreach 实现；torchtitan 默认用 PyTorch 的 `fused` 实现；
- FP8 训练：TE 的 delayed scaling 让 scale 与 amax 历史跨迭代保留，经 `get_extra_state` 写进 checkpoint，这是推理侧没有的有状态的算子契约。

核心问题是：

> **Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节？换成 FP8 保存省多少，代价是什么？[^q9] PyTorch 原生与 Megatron-LM + TE 两种做法，各把算子放在哪一层？[^q10]**

实践：读 `megatron/core/fusions/fused_bias_swiglu.py` 的 `SwiGLUFunction` 与 torchtitan 的 `models/common/feed_forward.py`，对照两种 SwiGLU 写法各保存了什么；在 CPU 上用 `torch.autograd.graph.saved_tensors_hooks` 打印 `nn.RMSNorm`、逐元素 SwiGLU 和照 Megatron 写的 `SwiGLUFunction`（bf16 与 FP8 两种保存）为反向保存的张量。

### 6. 训练算子与推理算子的对比

在前两篇的事实上做对照。用同一个 SwiGLU 在 Megatron-LM 和 vLLM 里的两种写法做主线。**训练和推理的算子是不是分开的？**

这一篇会讨论：

- 共享的部分：同一套 schema 与数学语义，训练只是多了反向算子（`native_functions.yaml` 里名字带 `backward` 的有 209 个）与求导规则；PyTorch 原语与编译器；大形状的前向 kernel（GEMM、FlashAttention 前向），prefill 与训练前向的形状相近；通信库 NCCL；
- 分叉的根源是形状：GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M；`gate_up` 投影在训练 M = 8192 时是 2493、在 decode M = 64 时是 62.9，H100 的拐点约 295 FLOP/字节，训练与 prefill 在拐点之上，decode 在拐点之下；
- 逐项对照：反向与状态、精度与格式、访存模式（分页 KV、变长 batch）、CUDA Graph（两边都用：torchtitan 把前向加反向录成一张、形状不许变，vLLM 按 51 个 token 数各录一张并补齐）、确定性（训练要两次运行相同，推理要批不变）、融合策略（训练融合要连反向一起写，推理没有这个包袱）、验收标准（梯度与收敛 vs 输出容忍度）；
- 结论：契约统一、实现分离；共享的边界在哪里，组织上契约、参考实现与测试基础设施共用一套，kernel 按负载分组。

核心问题是：

> **训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？[^q11]**

实践：这一篇没有配套脚本。把《推理侧算子》与《训练侧算子》的两张来源表逐行对齐，标出每一行是同一个 kernel、同一个库的不同 kernel，还是不同的库。

### 7. 算子库的分层与归属

治理的第一步是分清每个算子归谁。**算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？**

这一篇会讨论：

- 四层：硬件厂商的基础库（cuBLAS、cuDNN、NCCL 及其他厂商的同类库）、独立的领域算子库（FlashAttention、FlashInfer、DeepGEMM、TE）、深度学习框架与编译器（ATen、Inductor）、引擎专属算子（vLLM 的 `csrc`、SGLang 的 kernel 包、Megatron 的 `fusions`）；
- kernel 技术栈是与分层正交的维度：任何一层都可以用 CUTLASS 或 Triton 写，它们本身不放算子；
- 每层的维护者、发版节奏（按 tag 日期算：NCCL 约 16 周一个小版本，TE 约 4.5 周，PyTorch 约 8 周，FlashInfer 与 vLLM 约 2 周）、二进制交付方式；下层的版本要经上层逐级钉版本才到达引擎；用两个锚点表上的每一格对号入座；
- 层间契约的四种形式：精确的 wheel 版本、版本范围加运行时探测（Megatron-LM 的 120 处 `is_te_min_version`）、C ABI（vLLM 的 pynccl）、算子 schema 与 Python API；
- 组织边界：算法、框架、kernel 团队与硬件厂商之间，接口契约和性能验收标准签在哪一层；新模型为什么先用 PyTorch 原生实现跑通作为正确性基准，再按收益逐步下沉；
- **Java 经验参照**：JDK、Apache Commons 一类公共库、应用框架、业务代码的分层；对得上的是「越往下越稳定、越往上越贴业务」，对不上的是算子的下层（厂商库）往往是闭源二进制。

核心问题是：

> **两个锚点表里的每一格，分别属于哪一层、由谁维护？[^q12] 框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？[^q13]**

实践：这一篇没有配套脚本。读 vLLM 的 `cmake/external_projects/`、`requirements/cuda.txt` 与 SGLang 的 `python/pyproject.toml`，列出两个引擎各依赖哪些算子库、怎样接入。

### 8. 算子的放置判据

把「一个算子该放哪一层」变成可以逐条检查的判据。**一个新写的高性能算子，应该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商？**

这一篇会讨论：

- 六条判据：与引擎私有状态的耦合（KV cache 的分页布局、调度器的索引）、跨框架复用、算法收敛程度、硬件亲和度、发版与交付节奏、维护归属；
- 逐个判定七个算子：KV 写入（`reshape_and_cache_flash`）、FP8 块量化 GEMM、decode attention、RMSNorm、custom all-reduce、MoE、采样；
- 判据冲突时以哪条为准：状态耦合优先，因为跨层传递私有数据结构的接口代价最高；状态耦合高时先问能不能拆，读状态的 kernel 由库定义显式接口、翻译层留在引擎（decode attention、采样），拆不开的留在引擎（KV 写入）；
- 放错层的典型后果：放得太低，模型一改就要等下层发版，缺的功能补不上（FlashInfer 的采样 kernel 不接收每个请求的随机数状态，带种子的请求只能改用 vLLM 自己的实现）；放得太高，多个引擎各写一份、各修一遍 bug（SGLang 的 custom all-reduce 与 MoE Triton kernel 都改编自 vLLM）。

核心问题是：

> **`reshape_and_cache` 为什么留在 vLLM 里，而 FP8 block GEMM 可以交给 DeepGEMM？用六条判据逐条说明。[^q14]**

实践：这一篇没有配套脚本。拿自己框架里最近新加的三个算子，按六条判据填一张表，看结论与它们现在所在的位置是否一致。

### 9. 多实现的选择与回退

同一个算子在同一块卡上有好几个来源的实现，是推理引擎的常态。**这些实现怎样组织、怎样选、怎样回退？**

这一篇会讨论：

- 选择机制的两种：DispatchKey 按张量身份选，推理引擎按策略选；vLLM 的四套机制并存——`CustomOp` 按平台分派（四十多个层类用 `@CustomOp.register` 登记）、低比特线性层按每平台一张有序表选第一个 `can_implement` 的实现、`vllm.ir` 按可配置的优先级与 `supports_args` 选 provider、attention 后端全部求值后取优先级最高的；它们决定的时间点不同，因为选的东西耦合程度不同（attention 后端决定 KV cache 的形状，低比特 kernel 决定权重布局，只能在构造模型时选一次）；
- 好的选择层要满足的四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力；表尾有一个必定成功的实现，回退不会落空；选择结果可解释、可观测，全都不能做时把每个实现的拒绝理由一起报出来。四套机制没有一套四条全满足；
- 回退设计：每次调用随参数发生的回退（`IrOp.dispatch`）静默但留下日志，启动时一次决定的有兜底就回退并打 warning、没有兜底就报错，部署者显式指定的实现不可用时报错；参考实现兜底有性能代价（W4A16 若用反量化兜底，Llama-3-8B 一个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms）；
- 粒度的折中：原语、复合算子、整层大算子（vLLM 的 MoE 层：`FusedMoEFactory` 构造 `MoERunner`，经不透明的 `torch.ops.vllm.moe_forward` 调用）；粒度越大单点越快，但接口随模型变体膨胀（`FusedMoEFactory` 有 48 个参数）、编译器看不见内部、每个后端都要实现整层；Qwen3 加 QK-Norm 时模型只写原语，融合交给 `QKNormRoPEFusionPass`，不用重写任何算子；
- 越层写法：选择写进模型代码（`gpt_oss.py` 里的 `if current_platform.is_rocm()`）、写进 kernel 的 launch 函数（`cutlass_scaled_mm` 按 SM 版本与编译宏分支）、写进环境变量（`VLLM_USE_OINK_OPS`、16 个 `VLLM_ROCM_USE_AITER*`，vLLM 自己的 `TODO(luka/TJ) remove env vars completely`）。

核心问题是：

> **vLLM 的低比特线性层在 CUDA 上有 8 个候选，一个 W4A16、group size 128 的层是怎样选到实现的，全都不能做时会发生什么？[^q15] 整层大算子什么时候值得做？[^q16]**

实践：读 `vllm/model_executor/kernels/linear/__init__.py` 的 `choose_mp_linear_kernel` 与 `vllm/ir/op.py` 的 `_filter_priority_impls`，对比两套机制在「表尾回退」上的不同做法。

### 10. 数值契约与训推一致

讲「结果对不对」的标准。**推理结果和训练结果对不上，什么时候是 bug、什么时候是可以接受的误差？**

这一篇会讨论：

- 按数据类型分档的容忍度：`vllm/ir/tolerances.py` 的默认表（float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 放宽到 1.6e-2，float8_e4m3fn 1e-1），以及 RMSNorm 在 32768×16384 这类大形状上为什么要单独放宽；
- 不一致的根子是规约顺序：浮点加法不满足结合律，末位差在两个候选 token 的 logit 足够接近时会翻转贪心解码的 argmax；
- 三种不一致：同一实现在不同 batch 组成下不同（`rms_norm` 按 token 数选线程数、attention 按 batch 组成切分 KV、cuBLAS 按形状选 split-K）、不同实现之间不同（同一引擎里的 provider 与编译路径，训练器与推理引擎）、精度格式不同（FP8 对 bf16，偏差有方向）；同一输入多次运行不同（非确定性）作为对照，与批不变分开判别；
- RL 后训练作为核心案例：rollout 用推理引擎、训练用训练框架，同一份权重算出的 logprob 在 dense 模型上因规约顺序每 token 差 1e-4 到 1e-3，「推理 FP8、训练 bf16」再大一到两个数量级（[《RL 后训练基础设施（07）：异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）；
- 批不变模式：非量化线性层与 LM head 在所有 CUDA 架构上直接调用 Triton 的 persistent matmul；其余经 ATen 的矩阵乘，在 Ampere 上换成 Triton 实现，在 Hopper 与 Blackwell 上靠 cuBLAS 的 workspace 配置和关掉低精度规约来禁用 split-K；两种情况都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`；attention 后端要声明支持批不变，KV 方向不切分（FlashInfer 不支持）；
- 四级一致性（跨实现逐位相同、同实现批不变、容忍度内、分布一致）各要付出的性能，框架默认承诺到哪一级，谁来签字。

核心问题是：

> **同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？[^q17] vLLM 的批不变模式在 Hopper 上为什么不替换 `aten::mm`、只关掉 split-K，在 Ampere 上却要替换整个 GEMM？[^q18]**

实践：读 `vllm/model_executor/layers/batch_invariant.py` 的 `enable_batch_invariant_mode`；在 CPU 上把同一个 fp32 规约按两种分块顺序求和，比较结果的末位差；有 compute capability 8.0 以上的 GPU 时，用 vLLM 对比一个请求单独跑与混在 64 个请求里跑的逐 token logprob，再打开 `VLLM_BATCH_INVARIANT=1` 比一次。

### 11. 调优配置与性能回归

讲运行期的性能治理。**怎样保证线上选到的是最快且正确的实现，并且下个版本不会悄悄变慢？**

这一篇会讨论：

- 一次 MoE 调用怎样拿到分块参数：`fused_moe/configs/` 下的 330 个 JSON 按（专家数、中间维度、GPU 型号、量化方式、块形状）命名，按当前 batch 大小取最近的键，找不到文件时退回 `get_default_config`；
- 调优配置怎样生成：`benchmark_moe.py --tune` 在目标卡上对 18 个 batch 大小各测 1920 个组合，一个文件只覆盖一组形状、型号与量化方式；
- 调优配置的生命周期：文件里没有 kernel 的版本（61 个文件带的 `triton_version` 加载时被丢掉），kernel 改了照样被加载，还可能决定新代码路径开不开（swap-AB）；另有 9 个文件的名字加载器永远拼不出；
- 四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune，各自的可解释性、冷启动代价和过期能否被发现；
- 性能回归体系：kernel 层与引擎层两组基准都要手动运行，比较脚本不以失败退出；一次退化按「后端 → 调优文件命中 → kernel 层对比 → 换配置复原」逐层追，线性层可用 `VLLM_DISABLED_KERNELS` 排除某个 kernel 类，MoE 用 `--moe-backend` 固定后端、用 `VLLM_TUNED_CONFIG_FOLDER` 换配置，IR 算子由 `VllmIRLoweringPass` 在 debug 日志里打出选中的 provider。

核心问题是：

> **一个新 GPU 型号上线，MoE 层没有对应的调优文件，会发生什么、怎样发现？[^q19]**

实践：读 `vllm/model_executor/layers/fused_moe/fused_moe.py` 的 `get_config_file_name`、`get_moe_configs` 与 `benchmarks/kernels/benchmark_moe.py`，找出配置缺失时走的默认路径和那条警告；在 CPU 上给配置目录做一次体检：列出每个文件名能不能被加载器拼出来、带不带 `triton_version`、最后一次修改的日期。

### 12. 依赖、构建与交付

讲构建期的工程交付。**一个 kernel 改动从合入到用户能用，中间要经过什么？**

这一篇会讨论：

- 一个 vLLM 部署由哪些产物组成：wheel 里的扩展库、pip 依赖与镜像里的预编译包、运行时写进磁盘的 JIT 缓存；同一个 v0.28.0 有两种交付形态，`pip install vllm` 只带 FlashInfer 的源码，官方 Docker 镜像另装了预编译包；
- 外部库的三种接入方式：按 commit 从源码构建（vLLM 的 8 个 `external_projects`，5 个用自己组织的分支、3 个直接钉上游）、pip 钉版本（`flashinfer-python==0.6.16.post3`；`flashinfer-cubin` 不在 PyPI 上，`setup.py` 把它从 wheel 依赖里删掉，官方 Docker 镜像另装约 1.4 GiB 的 `flashinfer-jit-cache`）、运行时接入（vLLM 的 `vllm.general_plugins` 与 `vllm.platform_plugins` 插件；SGLang v0.5.19 经 Hugging Face 的 `kernels` 包从 Hub 下载 kernel，默认关闭）；
- JIT 编译与预编译两种分发方式：FlashInfer 首次调用时编译、缓存在 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`，路径带版本号，两个引擎各编各的；预编译的 `.so` 放在 `flashinfer-jit-cache`，NVIDIA 现成的 kernel 放在 `flashinfer-cubin`；
- ABI：wheel 是 `cp38-abi3`，一份 `.so` 给所有 Python 版本，DeepGEMM 的 pybind11 绑定例外，要按 Python 版本各编一份；PyTorch 的 stable ABI，vLLM 把 CUDA 算子迁到 `_C_stable_libtorch` 与 `_moe_C_stable_libtorch`（`TORCH_TARGET_VERSION` 限定只用 PyTorch 2.11 已有的接口，PyTorch 2.11 及以后都能加载）、只剩 ROCm 用旧的 `_C`，命名空间仍叫 `_C`，上层代码一行不改；
- arch list、编译时间与包体积的取舍；升级一个外部库（FlashInfer 0.6.16.post3 → 0.6.18）要改的四处与上线后第一次启动多做的事。

核心问题是：

> **vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？引入一个外部算子库时，按 commit 构建、pip 钉版本、运行时接入三种方式各适合什么情况？[^q20]**

实践：读 vLLM 的 `cmake/external_projects/vllm_flash_attn.cmake` 与 `CMakeLists.txt` 里 `_C_stable_libtorch` 的那一段；在 CPU 上用 `pip download flashinfer-python==0.6.18 --no-deps` 看 wheel 里带了什么。

### 13. 算子的准入与生命周期

把前面几篇串成一个算子从进入到退出的全过程。**一个新模型带来一个新算子，它要过哪些关口才进入稳定集合，什么时候删？**

这一篇会讨论：

- 一个算子在 vLLM 里的五个状态：提议（模型代码里的原语组合，作为参考实现）→ 实验（注册成 provider，只有显式写 `--ir-op-priority` 才会用上）→ 默认（平台的默认优先级表把它排在前面，或某个优化级别默认打开它的编译 pass）→ 弃用 → 删除；PyTorch 的稳定集合则是 `native_functions.yaml` 里带 `core` 标签的算子，是对编译器后端的接口承诺；
- 贯穿例子 `fused_add_rms_norm_static_fp8_quant`：2024-11 随一个融合 pass 合入，之后在 NVIDIA 上被 Inductor 生成的融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删；
- 每个关口的准入条件：自动执行的有注册时的 schema 逐字比对、注册矩阵（`test_rms_norm_registration` 里写死的每个平台能否使用的期望表）、与 `native` 的容忍度比对、`opcheck`；性能基准（`benchmarks/kernels/ir/bench_ir_ops.py`）不在任何 CI 步骤里，要作者自己跑、评审者判断；
- 评审流程：vLLM 由 `.github/CODEOWNERS` 指派评审者（没有覆盖 `/csrc` 的总条目），PyTorch 另有 `merge_rules.yaml`；用[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)里的团队契约对号入座；
- 弃用与删除：vLLM 的弃用政策只管用户可见的开关，标弃用并写明删除版本、下一个小版本默认关闭、再下一个小版本才删；kernel 没有调用者之后可以一次删掉，沿准入链倒着拆（CUDA PagedAttention 在 2026-07-02 删除）；PyTorch 删一个 ATen 算子要在兼容性检查的 allowlist 里加带日期的豁免，core 算子不能豁免。

核心问题是：

> **一个新模型带来一个新算子，从 Day-0 跑通到进入稳定集合，要依次满足哪些条件？[^q21]**

实践：这一篇没有配套脚本。在一份完整的 vLLM 克隆上用 `git log` 追两个算子：CUDA PagedAttention 从进入到删除的提交，RMSNorm 与量化融合从合入到被 Inductor 取代的提交，看参考实现、测试、基准与删除各在什么时候出现。

### 14. 算子在库之间的流动

把视角从一个框架拉到整个生态。**一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？**

这一篇会讨论：

- 贯穿例子：融合 all-reduce + RMSNorm 最早是 TensorRT-LLM 的内部 kernel，2025-06 移植进 FlashInfer，SGLang 在模型层、vLLM 以编译 pass 接入，vLLM 从接入到默认打开用了 215 天；
- 下沉：条件是复用面大、接口能不带引擎私有状态、引擎不再频繁改它、库团队能承担回归；下沉分三步（库里有了、引擎切过去并保留回退、引擎删掉自己的），到第三步维护负担才真正转移：PagedAttention 走完了三步，custom all-reduce 只被复制；
- 上浮：拿回的程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎；vLLM 的 FlashAttention 分支装着上游没有的接口参数（`cp_world_size`、`s_aux`）、自己的 CMake 构建与包名、stable ABI 绑定，DeepGEMM 则钉上游 `nv_dev` 分支的提交，kernel 不改，但 pybind11 绑定要按 Python 版本各编一份；SGLang 对 DeepGEMM 做了相反的选择，维护自己的分支；
- 跨引擎复用：vLLM 与 SGLang 同时依赖 FlashInfer 却钉在不同版本，同一个 `allreduce_fusion` 两边各写一份接入代码，各自升级、各自回滚；kernel hub 这种按 kernel 分发的方式对复用意味着什么；
- 下沉到框架：torchtitan 删掉自己的 Triton RMSNorm、改用 `nn.RMSNorm`，PyTorch 随后合入 `_fused_rms_norm`，签名不变，torchtitan 不改代码就拿到融合 kernel；
- 三种代价，以及下沉之后出了问题由谁止血：引擎留着不融合的路径，才能按条件关掉默认值等库发版。

核心问题是：

> **vLLM 为什么对 FlashAttention 维护自己的分支，对 DeepGEMM 却直接钉上游？[^q22]**

实践：这一篇没有配套脚本。在 GitHub 上比较 vLLM v0.28.0 钉住的 `vllm-project/flash-attention` 提交与上游 FlashAttention，看分支独有的提交改了什么（接口参数、构建、绑定）。

### 15. 多硬件生态的形态与兼容

讲同一个框架怎样同时服务多种硬件生态。**新硬件的适配工作应该落在哪一层，面对算子分布形态不同的几种生态，框架怎样同时兼容？**

这一篇会讨论：

- 不同硬件生态里各层算子由谁提供：Llama 一层在 CUDA、ROCm、XPU、TPU、CPU 五个平台上的来源，独立的领域算子库是否存在、硬件厂商的库覆盖到哪一层、kernel 代码放在主仓库里还是外部包里（按各家公开文档与源码比较）；
- 接入机制：PyTorch 的 `PrivateUse1`（先实现 12 个分配、视图与拷贝算子，其余靠组合实现或 CPU 回退）、vLLM 经 `vllm.platform_plugins` entry point 发现的 out-of-tree 平台插件；平台对象通过 `import_ir_kernels` 注册自己的 provider，通过 `get_default_ir_op_priority` 给出默认优先级；ROCm 平台在开了 CUDA Graph、`VLLM_ROCM_USE_AITER` 与 `VLLM_ROCM_USE_AITER_RMSNORM` 为真且不是 RDNA4 时，把 AITER 的 RMSNorm 排在前面；
- 覆盖矩阵：算子 × 数据类型 × 硬件 × 格式，缺口怎样回退，回退要不要报错；vLLM 低比特线性层按格式分九张表、每张按平台列候选，共 95 个条目、71 个类，插件平台不在任何一张表里，要用 `register_linear_kernel` 自己登记；四条回退路径（参考实现、模拟实现、组合实现、`cpu_fallback`）的代价差到数量级，attention 没有可退的参考实现；
- 框架层怎样设计，才能同时对接几种形态的生态，又不让硬件差异进入框架核心。

核心问题是：

> **接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？[^q23]**

实践：读 `vllm/platforms/rocm.py` 的 `get_default_ir_op_priority` 与 `vllm/kernels/aiter_ops.py`，看一个非 CUDA 平台怎样只通过注册 provider 和优先级接入，而不改 RMSNorm 的模型代码。

### 16. 系列总结与通关自测

这里把十五篇正文压成一张「问题 → 结论 → 必记数字」的表。判断题、跨篇综合题和面试题验能否说清取舍；[RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)验能否交付两个消费方都能复验的契约、门禁和迁移记录。


## 贯穿全系列的实践线

贯穿全系列的对象是**两张锚点表和一个 RMSNorm**：每篇回来补一层。各篇的实践分为 CPU 小实验和指定路径的源码阅读；最后在 [RMSNorm 通关任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)里，把注册、数值契约、选路和回滚串起来。

| 篇 | 动手做什么 | 要看到的东西 |
|---|---|---|
| 《一个算子从需求到交付》 | CPU 上定义一个带参考实现与 Fake 实现的自定义算子，跑 `opcheck` | schema 校验 · Fake 实现的作用 |
| 《算子的实现路线》 | CPU 上编译原语版本与不透明算子版本的「加残差 + RMSNorm + 量化」 | 各融成了几个 kernel · 融合在哪里断开 |
| 《算子的运行与排障》 | 读 `IrOp.dispatch` 与装表的源码，对照设计文档的调试一节 | 一次调用选中了谁 · 回退发生在哪一步 · 四类症状各看哪条日志 |
| 《推理侧算子》 | 读 attention 后端与 all-reduce 的源码，算消息大小 | prefill 与 decode 共用的调用 · 两步的 all-reduce 各走哪个实现 |
| 《训练侧算子》 | CPU 上打印 `nn.RMSNorm` 与三种 SwiGLU 写法为反向保存的张量 | 前向保存了什么 · FP8 保存省多少 |
| 《训练算子与推理算子的对比》 | 对齐两张来源表 | 同一 kernel / 同库不同 kernel / 不同库 |
| 《算子库的分层与归属》 | 列出 vLLM 与 SGLang 依赖的算子库 | 每个库所在的层与接入方式 |
| 《算子的放置判据》 | 按六条判据给三个算子填表 | 判据结论与实际位置是否一致 |
| 《多实现的选择与回退》 | 对比两套选择机制的回退 | 表尾回退的两种做法 |
| 《数值契约与训推一致》 | CPU 上用两种顺序做同一个规约；有 GPU 时对比单独跑与成批跑 | 末位差从哪来 · 批不变模式消掉了什么 |
| 《调优配置与性能回归》 | 追 MoE 配置缺失时的路径；给配置目录做一次体检 | 默认配置 · 谁会发现 · 加载器读不到的文件 |
| 《依赖、构建与交付》 | 下载 FlashInfer wheel 看内容 | 预编译与 JIT 的分工 |
| 《算子的准入与生命周期》 | 追 PagedAttention 与 RMSNorm 量化融合的提交历史 | 进入、被取代、删除各在什么时候 |
| 《算子在库之间的流动》 | 比较 vLLM 的 FlashAttention 分支与上游 | 分支上多了什么 |
| 《多硬件生态的形态与兼容》 | 读 ROCm 平台的 provider 与优先级 | 不改模型代码接入一个平台 |

表：各篇末尾「实践」对应的动手内容

所有涉及 GPU 时间的数字（kernel 耗时、各库的时间占比、批不变模式的性能代价）都引用论文、官方文档或公开基准，并注明来源与日期；CPU 上的计时只用来验证门禁机制，不代表目标卡的性能。

与它平行的源码阅读线：

| 篇 | 项目 | 源码位置与看点 |
|---|---|---|
| 《一个算子从需求到交付》 | vLLM v0.28.0、PyTorch v2.14.0 | `vllm/ir/op.py`、`vllm/ir/ops/layernorm.py`、`vllm/kernels/vllm_c.py` · `native_functions.yaml`、`torch/library.py` |
| 《算子的实现路线》 | vLLM v0.28.0 | `vllm/model_executor/custom_op.py` 的 `dispatch_forward` · `vllm/compilation/passes/fusion/` · `vllm/compilation/passes/ir/lowering_pass.py` |
| 《算子的运行与排障》 | vLLM v0.28.0 | `vllm/ir/op.py` 的 `dispatch`、`_filter_priority_impls` · `vllm/compilation/passes/ir/lowering_pass.py` · `vllm/platforms/cuda.py` 的 `get_default_ir_op_priority` · `docs/design/vllm_ir.md` |
| 《推理侧算子》 | vLLM v0.28.0 | `vllm/v1/attention/backends/flash_attn.py` · `vllm/v1/worker/gpu/`（Model Runner V2） · `csrc/libtorch_stable/torch_bindings.cpp` · `vllm/platforms/cuda.py` 的 attention 后端优先级 · `vllm/distributed/device_communicators/cuda_communicator.py` |
| 《训练侧算子》 | torchtitan v0.3.0、Megatron-LM core_v0.18.0、TE v2.18 | `torchtitan/models/common/` · `megatron/core/fusions/` · `transformer_engine/pytorch/attention/`、`module/base.py` 的 `get_extra_state` |
| 《训练算子与推理算子的对比》 | PyTorch v2.14.0 | `tools/autograd/derivatives.yaml` · `_fused_rms_norm` 与 `_fused_rms_norm_backward` |
| 《算子库的分层与归属》 | vLLM v0.28.0、SGLang v0.5.19 | `cmake/external_projects/`、`requirements/cuda.txt` · `python/pyproject.toml` |
| 《算子的放置判据》 | vLLM v0.28.0 | `csrc/libtorch_stable/cache_kernels.cu` 的 `reshape_and_cache_flash` · `vllm/utils/deep_gemm.py` |
| 《多实现的选择与回退》 | vLLM v0.28.0 | `vllm/model_executor/kernels/linear/__init__.py` 的 `choose_mp_linear_kernel` · `vllm/config/kernel.py` 的 `IrOpPriorityConfig` · `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` · `vllm/compilation/passes/fusion/qk_norm_rope_fusion.py` |
| 《数值契约与训推一致》 | vLLM v0.28.0 | `vllm/ir/tolerances.py` · `vllm/model_executor/layers/batch_invariant.py` |
| 《调优配置与性能回归》 | vLLM v0.28.0 | `vllm/model_executor/layers/fused_moe/configs/`、`fused_moe.py` · `benchmarks/kernels/benchmark_moe.py` |
| 《依赖、构建与交付》 | vLLM v0.28.0、FlashInfer v0.6.18 | `CMakeLists.txt` 的 `_C_stable_libtorch` · `vllm/plugins/__init__.py` · `flashinfer/jit/env.py` |
| 《算子的准入与生命周期》 | vLLM v0.28.0、PyTorch v2.14.0 | `tests/kernels/ir/`、`.github/CODEOWNERS`、`docs/contributing/deprecation_policy.md` · `native_functions.yaml` 的 `core` 标签、`test/forward_backward_compatibility/check_forward_backward_compatibility.py` |
| 《算子在库之间的流动》 | vLLM v0.28.0、FlashInfer v0.6.18 | `cmake/external_projects/vllm_flash_attn.cmake`、`deepgemm.cmake` · `vllm/compilation/passes/fusion/allreduce_rms_fusion.py` · `flashinfer/comm/` |
| 《多硬件生态的形态与兼容》 | vLLM v0.28.0、PyTorch v2.14.0 | `vllm/platforms/rocm.py`、`vllm/kernels/aiter_ops.py` · `PrivateUse1` 分发键 |

表：各篇的源码阅读位置


## 前置要求与说明

### 前置要求

- 会用 Roofline 判断一个 kernel 是算力受限还是带宽受限（[《GPU Kernel 工程（01）：GPU 为什么这样设计——硬件结构与 Roofline》](/gpu-architecture-and-roofline.html)；本系列在用到 GEMM 算术强度的地方会复述所需的最小集）；
- 理解 PyTorch 的算子系统：schema、DispatchKey、自定义算子、Meta 与 Fake 实现（[《PyTorch 深度实践（06）：Dispatcher 与算子系统》](/pytorch-dispatcher-and-operator-system.html)、[《PyTorch 深度实践（07）：C++ 扩展与自定义算子》](/pytorch-cpp-extension-and-custom-operators.html)）；
- 知道 `torch.compile` 的三段与融合的收益来源（[《PyTorch 深度实践（08）：编译执行与图优化》](/pytorch-compilation-and-graph-optimization.html)）；
- 见过推理引擎里的算子：融合、量化 GEMM、attention 后端、CUDA Graph（[《大模型推理系统揭秘（06）：GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《GPU Kernel 工程（09）：量化与融合 kernel》](/quantization-and-fused-kernels.html)）；
- 见过训练引擎的显存账与重计算（[《大规模训练工程（01）：训练任务的状态解剖——显存账与 MFU》](/training-state-anatomy-memory-and-mfu.html)）。

不要求：

- 会写 CUDA kernel；
- 用过 torchtitan、Megatron-LM、SGLang 或 Transformer Engine；
- 了解 FlashInfer、DeepGEMM 等库的内部实现。

### 框架与版本基线

括号内为 GitHub 公开 Release 日期（上海时间）。

- **PyTorch v2.14.0**（2026-09-03）：算子契约、Dispatcher、`torch.library`、SDPA 与 FlexAttention；
- **vLLM v0.28.0**（2026-08-26）：推理侧锚点，CustomOp、`vllm.ir`、kernel 选择、编译 pass、批不变模式、外部项目构建；
- **SGLang v0.5.19**（2026-09-05）：kernel 依赖与 JIT kernel，作为 vLLM 的对照；
- **FlashInfer v0.6.18**（2026-08-29）：独立领域算子库的代表，也是 SGLang v0.5.19 钉住的版本；
- **torchtitan v0.3.0**（2026-09-03）：训练侧锚点之一，PyTorch 原生组件的训练做法；
- **Megatron-LM core_v0.18.0**（2026-06-23）：训练侧锚点之二；
- **Transformer Engine v2.18**（2026-08-15）：训练侧的领域算子库。

硬件以 **H100 SXM**（80 GB HBM3，BF16 dense 约 989 TFLOPS，HBM 带宽 3.35 TB/s，Roofline 拐点约 295 FLOP/字节）为默认分析对象，Blackwell 只在后端选择不同的地方出现。各项目都在快速迭代，正文以**构成、判据与取舍**为主，源码引用只到目录、类与函数，不引用行号。

### 关于其他硬件

正文的例子以 NVIDIA GPU 为主，因为两个锚点框架的默认路径在它上面。ROCm 在 vLLM 里有完整的平台实现与 AITER provider，作为「非 CUDA 平台怎样接入」的例子出现在《多实现的选择与回退》与《多硬件生态的形态与兼容》里；其他硬件只在生态形态的比较中出现，依据各家公开的文档与源码。

### 关于 SGLang

SGLang 与 vLLM 在算子层的做法大体相同，本系列不对它做逐篇的源码对照，只在依赖、交付与跨引擎复用这三处作为对照出现：它把更多 kernel 交给独立的包与外部库，这在《依赖、构建与交付》《算子在库之间的流动》里正好是 vLLM 的反面。


## 章节目录

1. [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)
2. [《算子的实现路线》](/operator-implementation-routes.html)
3. [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)
4. [《推理侧算子》](/inference-side-operators.html)
5. [《训练侧算子》](/training-side-operators.html)
6. [《训练算子与推理算子的对比》](/training-vs-inference-operators.html)
7. [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)
8. [《算子的放置判据》](/operator-placement-criteria.html)
9. [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)
10. [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)
11. [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)
12. [《依赖、构建与交付》](/dependencies-build-and-delivery.html)
13. [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)
14. [《算子在库之间的流动》](/operators-flowing-between-libraries.html)
15. [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)
16. [《系列总结与通关自测》](/operator-engineering-series-recap-and-self-test.html)


## 最终目标

读完这套系列之后，面对任何一个训练或推理框架的算子层——无论是从零设计的、从别人手里接过来的，还是在评审和面试里被追问的——读者应该能够回答：

| 读者带着的问题 | 去哪一篇 | 那一篇给的答案 |
|---|---|---|
| 写一个工业级的算子，除了 kernel 还要交出什么？ | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html) | 四步各交出什么：契约、实现、测试、交付，各写在哪个文件，以及它们在 PyTorch 里的对应物 |
| 这个算子该组合、交给编译器还是手写？用什么技术栈？ | [《算子的实现路线》](/operator-implementation-routes.html) | 四条实现路线的适用范围，技术栈换来与锁定的东西 |
| 线上这次调用跑了哪个实现？结果不对或变慢先查哪里？ | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) | 四个选择点与优先级表，编译时的替换与融合 pass，不透明算子与 CUDA Graph 的约束，四个定位手段与四类症状 |
| 推理引擎跑一步，每个算子来自哪个库？ | [《推理侧算子》](/inference-side-operators.html) | prefill 与 decode 的逐算子来源，推理特有的五类契约 |
| 训练框架跑一步，每个算子来自哪个库？ | [《训练侧算子》](/training-side-operators.html) | 两种做法的逐算子来源，反向、保存激活、重计算、优化器、FP8 状态 |
| 训练和推理的算子是不是分开的？ | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) | 共享与分叉的逐项比较，以及背后的 Roofline 原因 |
| 算子库分几层管理？各层归谁？ | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) | 四层的定义、发版节奏、维护归属、团队契约 |
| 这个新算子该放进哪一层？ | [《算子的放置判据》](/operator-placement-criteria.html) | 六条判据与逐个判定的案例 |
| 多个实现怎样选、怎样回退？算子拆多细？ | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) | 粒度的折中、选择机制、回退设计、越层写法 |
| 结果对不上，是不是 bug？ | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) | 三种不一致的判别与各级一致性的代价 |
| 线上是不是最快的实现？会不会悄悄变慢？ | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) | 选择策略、调优配置的生命周期、回归体系 |
| 外部算子库怎样引入和升级？ | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) | 三种接入方式、JIT / AOT、ABI 与包体积的取舍 |
| 新算子怎样进入稳定集合，什么时候删？ | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) | 各关口的准入条件、评审流程、下线方式 |
| 什么时候该把算子沉到下面，什么时候又要拿回来？ | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) | 下沉、上浮、跨引擎复用的条件、代价与案例 |
| 新硬件怎样接入？不同硬件生态怎样同时兼容？ | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) | 生态形态的差异、接入机制、覆盖矩阵与回退 |

表：读者带着的十四个问题各去哪一篇

最终目标是四种能力：

1. **拆解能力**：拿到任何一个框架，能把一步训练或推理里的每个算子追到它最终的 kernel、所属的库和维护者，说清它的契约多出了哪几样东西；
2. **决策能力**：一个新算子来了，能按判据决定它放在哪一层、拆多细、用哪条实现路线、怎样与已有实现共存；
3. **治理能力**：能交付数值契约及反例、带分母和负责人的覆盖表、带基线与阈值的性能门禁，以及改默认、回滚和删除的验收记录；
4. **生态建设能力**：能让两个消费方用各自的薄适配器跑同一份契约测试，交付支持版本与设备矩阵，明确谁发版、谁签集成、谁负责缺口、谁在回归时止血。以[《系列总结与通关自测》中的 RMSNorm 任务](/operator-engineering-series-recap-and-self-test.html#rmsnorm-capstone)的产物验收。

这是 AI-Infra 引擎层在「算子」这个横截面上的总结：训练与推理两条线在这里第一次被放在同一张表上比较，引擎与它依赖的算子库在这里第一次被当作一个生态来看。


[^q0]: 分四步回答。单个算子：由契约（名字、schema、可执行的参考语义、按数据类型的容忍度）、多个实现、选择、与编译器的接口、测试、交付六样组成，实现路线有原语组合、编译器生成、图上替换、手写四种。两类负载：训练与推理共享契约与大形状前向 kernel，因 GEMM 的 M 不同而在反向与状态、精度格式、访存、运行时约束上分叉。治理：算子库分为硬件厂商库、独立领域库、框架与编译器、引擎专属四层，按六条判据决定归属；引擎内用参考实现加可配置优先级加必定成功的回退组织多个实现；用容忍度与可选的一致性模式保证正确，用调优配置的生命周期与回归体系保证性能，用钉版本、ABI 与构建策略保证交付，用准入关口管理进入与退出。生态：算子随复用程度与接口稳定程度在库之间下沉或上浮，框架以统一的契约兼容不同形态的硬件生态。详见[「系列的整体主线」](#系列的整体主线)。
[^q1]: 四样，按开发顺序：契约，是 `vllm/ir/ops/layernorm.py` 里用 `@register_op` 注册的参考实现，连同容忍度和输入生成器；实现，是 `vllm/kernels/` 下用 `register_impl` 注册的 provider，手写 kernel 另有 `csrc/libtorch_stable/` 下的 C++ / CUDA 源码；测试，是 `tests/kernels/ir/test_layernorm.py` 里的参数化用例，每个 provider 自动和参考实现比对；交付，是 `torch_bindings.cpp` 里的 `STABLE_TORCH_LIBRARY` 注册和编进 wheel 的 `_C_stable_libtorch` 扩展。详见本系列[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)。
[^q2]: 在 `import` 注册这个 provider 的模块时就失败，抛 `ValueError`。`IrOpImpl` 用 `torch.library.infer_schema` 从实现函数推出 schema，与参考实现的 schema 逐字比较：多一个 `block_size: int = 256`，schema 末尾就多一段 `SymInt block_size=256`，比较不通过，错误信息里同时打印两份 schema。契约（签名）不一致在注册时失败，参数不支持则在调用时静默回退到表里的下一个实现。详见本系列[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)。
[^q3]: 因为开编译时有融合可做，不开时没有。以下字节数按主体张量单次读写计。不开编译时，`native` 只能按原语逐个执行（`rms_norm` 是 8 个 kernel、每元素读写 36 字节），手写的 `vllm_c` 是 1 个 kernel、4 字节，单点快就是全部，所以默认表是 `["vllm_c", "native"]`。开编译时，`VllmIRLoweringPass` 把 `native` 的原语替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节）；若选 `vllm_c`，换进图的是对 `torch.ops._C.rms_norm` 的不透明调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认表是 `["native"]`。例外是块量化 FP8 权重：H100 上手写的分组量化比 Inductor 生成的快，vLLM 自动打开 `quant_fp8`，`RMSNormQuantFusionPass` 随之打开，把「`fused_add_rms_norm` + 分组量化」换成手写的融合 kernel，把断开的融合接回去。详见本系列[《算子的实现路线》](/operator-implementation-routes.html)。
[^q4]: 按场景分层押注，并控制数量。极限性能的核心路径（GEMM、attention 主路径）用 CUTLASS / CuTe 或其 Python DSL，换来新硬件特性的第一时间支持，锁定在单一厂商、单一架构和少数专家；数量多、迭代快的融合算子先交给编译器（Inductor 生成 Triton），做不了的再用 Triton 一类块级语言手写，换来开发效率与一定的可移植性，代价是极限性能、对编译器版本的依赖和按 GPU 型号的调优配置；其他硬件用各自厂商的 kernel 语言；TileLang、Helion 这类新语言先在少数算子上试。每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和人才成本。vLLM v0.28.0 自己用到了 CUDA C++、CUTLASS、CuTe DSL、Triton、TileLang、Helion 六种。详见本系列[《算子的实现路线》](/operator-implementation-routes.html)。
[^q5]: 不开编译时依次经过：模型层的 `RMSNorm`（一个 `CustomOp`，构造时 `dispatch_forward` 在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`（契约是 `vllm/ir/ops/layernorm.py` 的参考实现，注册为 `torch.ops.vllm_ir.rms_norm`），直接进 `IrOp._inner_call`；`IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 与 `supports_args` 选出 `vllm_c`；`vllm_c` provider 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher，按 CUDA 键查到 `_C_stable_libtorch` 里注册的函数；最后启动 `layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，`VllmIRLoweringPass` 用 Fake 张量调用 `dispatch` 选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。详见本系列[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。
[^q6]: 起不来先看启动报错；已经运行，再用 `VLLM_LOGGING_LEVEL=DEBUG` 对照优先级表和选择日志。没有跳过日志不等于选中了目标，命中缓存时也可能没有选择汇总，必要时查 trace。切 `native` 或先单关 CUDA Graph 再切 eager，用来缩小范围，不能直接归因。详见本系列[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。
[^q7]: 投影 GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 为 64 时，`down_proj`（$$K = 14336$$、$$N = 4096$$、bf16）是 62.7 FLOP/字节，五个投影都在 62 到 63 之间，远低于 H100 的拐点约 295，带宽受限；8192 个 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 CUDA 上对未量化的线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要把 kernel、参数、地址和形状全部固定：纯 decode 的 batch 每个请求 1 个 token，按请求数补齐后能录整张图；含 prefill 的 batch 每个请求的 Q 长度每步不同，在 512 个 token 以内分段捕获，KV 写入与 attention 留在图外；超过最大捕获大小 512（如 8192 个 token 的 prefill）就不用图。详见本系列[《推理侧算子》](/inference-side-operators.html)。
[^q8]: 输出预分配并作为可变参数传入（`silu_and_mul(Tensor! result, Tensor input) -> ()`），是为了让调用者决定输出放在哪，并让地址在 CUDA Graph 重放时不变；跨步的持久状态（`reshape_and_cache_flash` 原地写 `Tensor! key_cache`）是为了不重算已处理 token 的 K、V；低比特权重格式是为了在带宽受限的 decode 上少读字节，4 bit 权重把读权重的下限从约 4.48 ms 降到约 1.12 ms，代价是权重被重排成选中 kernel 自己的格式；采样是生成的最后一步，训练里没有，它的「对」按分布定义，FlashInfer 的实现只保证统计上等价，所以有显式 seed 的请求不走它；可被 CUDA Graph 捕获是为了省掉 decode 每步三百多次 kernel 启动的 CPU 开销，要求地址固定、补齐行无副作用、不做主机同步、通信缓冲区预先注册。详见本系列[《推理侧算子》](/inference-side-operators.html)。
[^q9]: Llama 无 bias，Megatron-LM 用的是 `SwiGLUFunction`，它保存 `linear_fc1` 的输出，形状 [8192, 2 × 14336]，bf16 下一层 8192 × 28672 × 2 字节 = 448 MiB，32 层约 14 GiB。打开 `fp8_input_store`（`--activation-func-fp8-input-store`）后以 float8_e4m3fn 保存，224 MiB 一层，32 层省 7 GiB。代价：转换不带 scale，绝对值超过 448 的饱和、很小的值变成 0，反向用的输入带量化误差，梯度随之带误差（前向输出不受影响）；前向、反向各多一次转换，各读写 672 MiB，按 3.35 TB/s 约 0.21 ms；反向转回 bf16 时临时多出 448 MiB。作为对照，torchtitan 的逐元素写法不开重计算时存三个 [8192, 14336]，共 672 MiB。详见本系列[《训练侧算子》](/training-side-operators.html)。
[^q10]: PyTorch 原生（torchtitan v0.3.0）几乎全部放在框架与编译器这一层：归一化是 ATen 的 `_fused_rms_norm`，投影是 `nn.Linear` 到 cuBLAS，attention 默认是 FlexAttention 经 `torch.compile` 生成的 Triton kernel，激活与损失是 ATen 算子，优化器是 PyTorch 的 fused AdamW。Megatron-LM + TE 把归一化加投影（`TELayerNormColumnParallelLinear`，两处 RMSNorm 都并进后面的线性层）、attention（`TEDotProductAttention`）放在 TE 这个独立领域库里；SwiGLU（`SwiGLUFunction`）与交叉熵（`fused_vocab_parallel_cross_entropy`）用自己的融合算子；优化器依次尝试 TE、Apex、PyTorch，退到最后一级时用 foreach 实现。两边的通信都是经 `torch.distributed` 调 NCCL。详见本系列[《训练侧算子》](/training-side-operators.html)。
[^q11]: 契约统一、实现分离。共享的是契约与下层：同一套 schema 与数学语义（训练多出 209 条名字带 `backward` 的定义和 `derivatives.yaml` 的 688 条求导规则），用 PyTorch 原语写的参考实现，`F.linear` → cuBLAS 的 GEMM，FlashAttention 一族与 FlexAttention，NCCL。分叉的是 kernel，根源有两个：要不要反向，决定了契约形式（返回新张量还是预分配输出）、保存什么、融合和验收；M 多大、变不变，决定了屋顶模型上的位置（`gate_up` GEMM 训练时 2493、decode 时 62.9，拐点 295）、访存方式（分页 KV、decode 的 attention 靠 split-KV 补并行度）、CUDA Graph 的用法（训练录前向 + 反向一张图，推理按 51 个 token 数各录一张）和精度格式的取舍。组织上契约、参考实现与测试共用一套，kernel 按负载分组。详见本系列[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。
[^q12]: 推理表（vLLM v0.28.0，H100，默认 `-O2`，TP=2）：投影的 cuBLAS、logits 汇集用的 all-gather（NCCL）属厂商库，由 NVIDIA 维护；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 与 all-reduce 都换成 vLLM 自己的 kernel；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、attention、激活、损失、优化器都在框架层，投影与通信在厂商层；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，SwiGLU 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。详见本系列[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。
[^q13]: 写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收，而不是写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.28.0 的 `benchmark_rmsnorm.py` 已有三层实现的对比和 40 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。新模型先用 PyTorch 原生实现跑通作为正确性基准，再按收益逐层下沉，原生实现不删。详见本系列[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。
[^q14]: 状态耦合：`reshape_and_cache_flash` 的八个参数里六个来自 vLLM 的私有结构（后端定义的 KV 布局、由调度器块号算出并用 -1 表示跳过的 `slot_mapping`、17 种取值的 `kv_cache_dtype`、`Attention` 层的 scale 缓冲区），DeepGEMM `fp8_gemm_nt` 的参数只有激活、权重、各自的 scale 和输出。跨框架复用：KV 写入只有 vLLM 用，DeepGEMM 被多个推理引擎复用（vLLM、SGLang 和 FlashInfer 的 MoE 专家并行后端都调用它）。算法收敛：vLLM 的 KV 存储类型从 v0.10.0 的 5 种变成 v0.28.0 的 17 种，FP8 块量化的契约固定为 1 × 128 激活分组、128 × 128 权重分块。硬件亲和：KV 写入是带宽受限的拷贝，DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 分别编译。发版节奏：KV 写入要跟着新 KV 格式随 vLLM 两周一版，FP8 GEMM 契约稳定，按提交钉上游即可。维护归属：KV 格式的不变量只有 vLLM 能测，DeepGEMM 由 DeepSeek 的仓库维护。所以前者是引擎专属，后者交给独立领域库；交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。详见本系列[《算子的放置判据》](/operator-placement-criteria.html)。
[^q15]: 量化方法先把这一层装成 `MPLinearLayerConfig`（权重类型、激活类型、group size、有没有 zero point、`g_idx`），部署者设置了 `--linear-backend` 时先把候选表过滤成只剩这个后端；`choose_mp_linear_kernel` 再沿 CUDA 的八个候选（按性能排好）依次检查：在 `VLLM_DISABLED_KERNELS` 里的跳过，`get_min_capability()` 高于当前 GPU 的跳过，调用 `can_implement(config)`，第一个返回真的被选中。在 H100 上，Llama-3-8B GPTQ 的 `qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受，选中后权重被重排成 Machete 的布局。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退：CUDA 表里没有参考实现兜底。详见本系列[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。
[^q16]: 只在结构稳定且收益显著的地方。整层算子（vLLM 的 MoE 层：`FusedMoEFactory` 构造 `MoERunner`，经不透明的 `torch.ops.vllm.moe_forward` 调用）把路由、按专家重排、grouped GEMM、激活与合并放进一个算子，单点性能最好；代价是接口随模型变体膨胀（`FusedMoEFactory` 有 48 个参数），编译器看不见内部、无法和外部操作融合，每个后端都要实现整层或拆成可组合的段，模型结构一改就要加参数或新写变体。MoE 层在多个模型间结构一致、收益大，值得做，vLLM 也在内部把它拆成 PrepareAndFinalize 与 Experts 两段以避免组合爆炸；其他地方以原语和复合算子为主，复合算子由编译 pass 替换进图（如 `QKNormRoPEFusionPass`），Qwen3 加了 QK-Norm 也不需要重写任何算子。详见本系列[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。
[^q17]: 默认配置下不是 bug。vLLM 默认只承诺容忍度级的一致：`rms_norm` 的 CUDA kernel 按 token 数把线程上限定为 1024 或 256（hidden 4096、bf16 时实际是 512 或 256 个线程），Triton attention 在请求少、全是 decode 时把 KV 切成 16 段，cuBLAS 按形状选不选 split-K，同一个请求的同一行在不同 batch 里按不同顺序规约，末位不同；两个候选 token 的 logit 足够接近时，贪心解码的 argmax 会翻转，之后的输出全部分叉。vLLM 自己的测试 `test_logprobs_without_batch_invariance_should_fail` 要求默认模式下出现这种差异。打开 `VLLM_BATCH_INVARIANT=1` 后仍然不同，才是 bug。详见本系列[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。
[^q18]: vLLM v0.28.0 的源码注释认为 Hopper 与 Blackwell 上批相关差异的唯一来源是 split-K，所以那里不替换 `aten::mm` 一类入口，只把 `CUBLAS_WORKSPACE_CONFIG` 设成 `:16:8`（128 KiB）、`CUBLASLT_WORKSPACE_SIZE` 设成 1 KiB，并把 `allow_bf16_reduced_precision_reduction` 设成 `(False, False)` 关掉低精度规约与 split-K，cuBLASLt 选不了需要 workspace 的跨 CTA 规约算法；Ampere 一族上注释说不能只靠 cuBLASLt 保证，所以把 `mm`、`addmm`、`matmul`、`linear` 换成 Triton 的 persistent matmul。两种情况下都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`。另外，模型里的非量化线性层和 LM head 在批不变模式下不经过 ATen，在所有 CUDA 架构上都直接调用 Triton 的 persistent matmul，Hopper 上「只关 split-K」只适用于其余经 ATen 的矩阵乘。详见本系列[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。
[^q19]: 结果仍然正确，性能可能变差，几乎没有人会注意到。`get_config_file_name` 按（专家数、中间维度、GPU 型号、量化方式、块形状）拼出的文件名在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里都找不到时，`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal!」的警告（每台机器只打一次），`try_get_optimal_moe_config` 改用 `get_default_config` 按 M 和专家数的阈值算分块。没有指标、没有异常，发现靠读启动日志，或在这块卡上跑基准与别的卡对比；修复是在这块卡上跑 `benchmarks/kernels/benchmark_moe.py --tune`，把结果放进 `VLLM_TUNED_CONFIG_FOLDER` 或提交上游。更隐蔽的是反过来的情况：配置文件里没有 kernel 的版本，kernel 改了，旧配置照样被加载，连警告都没有。详见本系列[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。
[^q20]: 意味着两个引擎的 PyPI 元数据各写了一个 `==`（vLLM 0.28.0 是 `flashinfer-python==0.6.16.post3`，SGLang 0.5.19 是 `==0.6.18`），pip 无解，两者不能装进同一个 Python 环境；0.6.17、0.6.18 里的修复只有 SGLang 的用户拿到；FlashInfer 的 JIT 缓存路径带版本号，两边各编各的；FlashInfer 改了接口，vLLM 只探测能力、不查版本，要到下次改钉版本才发现，不兼容时可能静默换后端。三种接入方式：按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改它的代码、要统一编译设置与架构列表、或上游没有可用发布的库，代价是构建时间、wheel 体积和 ABI 都由引擎承担；pip 钉版本适合接口稳定、自己发版并负责预编译的库，代价是只能跟上游节奏、一个环境只能一个版本；运行时接入（vLLM 的插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载 kernel）适合只有部分部署需要、引擎不想维护的实现，引擎不必发版，代价是兼容性交给部署者，出错时只表现为能力探测失败、静默回退。详见本系列[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。
[^q21]: 以 vLLM v0.28.0 的 IR 算子为准，依次是：一、Day-0：在模型代码里用 PyTorch 原语写出这个计算并跑通，它是语义定义和回退；二、契约：注册成带 schema 的算子，Fake 实现默认由参考实现充当，按需写容忍度例外，必须注册输入生成器，在 `IrOpPriorityConfig` 加字段；三、实验：手写 kernel 注册成 provider，`import` 时过 schema 逐字比对，测试里过注册矩阵（`test_rms_norm_registration` 里写死的每个平台能否使用的期望表）、与 `native` 的容忍度比对和 `opcheck`，这时只有显式写 `--ir-op-priority` 才会用上；四、默认：在目标硬件上用 `benchmarks/kernels/ir/` 下的基准证明更快（手动运行，不在 CI 里，由评审者判断），由 `.github/CODEOWNERS` 指派的维护者批准后写进平台的 `get_default_ir_op_priority`，这时才算进入稳定集合。v0.28.0 的 IR 算子只有 `rms_norm` 与 `fused_add_rms_norm`，attention 变体不走 IR 算子，而是作为 attention 后端接入，候选与能力声明写在后端类上，但关口的顺序相同。详见本系列[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)。
[^q22]: FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（DCP 用的 `cp_world_size`、attention sink 的 `s_aux`、选 FA2 / FA3 / FA4 的 `fa_version`）、自己的 CMake 构建与安装到 `vllm/vllm_flash_attn` 的包名、PyTorch stable ABI 绑定；vLLM v0.28.0 之前一年改了 32 次钉的提交，其中 3 次回滚，分支让它按自己的节奏发版和回滚，代价是与上游同步（分支独有 88 个非合并提交）。DeepGEMM 的 kernel vLLM 不改，钉上游 `nv_dev` 分支的一个提交即可；但钉上游也有代价：pybind11 绑定逼它按 Python 版本各构建一份、DeepGEMM 留在 ABI 审计白名单上、`deep_gemm.py` 要维护兼容层，`deepgemm.cmake` 的注释写明要解决只能等上游改或维护分支。SGLang 对 DeepGEMM 做了相反的选择，维护换成 TVM FFI 绑定的 `sgl-project/DeepGEMM` 分支。详见本系列[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。
[^q23]: 插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退、`torch.distributed` 进程组后端）；vLLM 的平台类（`PlatformEnum.OOT`、设备类型、分发键、worker、通信类，经 `vllm.platform_plugins` 组发现）；算子实现与默认选择（`import_ir_kernels` 里注册的 provider、`get_default_ir_op_priority` 给的默认优先级、`get_attn_backend_cls` 返回的 attention 后端、`register_oot` 替换的 `CustomOp`、`register_linear_kernel` 登记的低比特 kernel）；覆盖矩阵里的缺口与回退定义（哪些格子走参考实现、哪些报错）。其中 attention 没有可退的参考实现，插件不覆盖 `get_attn_backend_cls` 就直接报错。不该碰的：算子契约与参考实现（`vllm/ir/ops/`、容忍度表）、模型代码、调度器与 KV cache 管理、其他平台的优先级表。需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。详见本系列[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)。
