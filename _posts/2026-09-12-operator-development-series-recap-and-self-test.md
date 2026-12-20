---
layout: post
series: operator-development
title: "算子开发（11）：系列总结与通关自测"
subtitle: "Operator Development: Series Recap and Self-Test"
date: 2026-09-12 20:00:00
tags: [Operator, Kernel, PyTorch, vLLM, Quantization, Attention, MoE, AI, AI-Infra]
catalog: true
updated: 2026-12-19
---

> **更新 @2026-12-19**：本系列的 vLLM 源码引用基于 v0.35.0（2026-12-08 发布，晚于本文日期）。vLLM IR 在 v0.35.0 里仍在使用，但上游已标为弃用，本系列只讲它的思想。

本系列的正文回答了[总纲](/operator-development-from-kernel-to-engine.html)提出的一个问题：**手里有一个算得又对又快的 kernel，离「模型跑起来时真的调到它」还差哪些东西**。第一部分先讲实现路线，再把后面各篇共用的六块骨架用在什么都不绑的一类算子上（[《算子的实现路线》](/operator-implementation-routes.html)、[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html)）；之后按算子绑的东西由少到多排开，第二部分是绑了东西的推理算子（[《低比特线性层》](/low-bit-linear-layer-operators.html)、[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)、[《MoE 层》](/moe-layer-operators.html)、[《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html)）；第三部分是训练侧（[《带反向的算子》](/operators-with-backward.html)、[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)）；第四部分把多个实现放在一起（[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)、[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)）。源码基线是 vLLM v0.35.0、PyTorch v2.14.0、Megatron-LM core_v0.18.0、Transformer Engine v2.18、torchtitan v0.3.0，例子默认是 Llama 3 8B 和 H100。

各篇自测考核单篇的机制，这里把各篇连起来：先用题目练计算、归类和取舍，再用一份[动手任务清单](#d-掌握判据)验收「拿到一类算子的需求能不能下手」。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

本系列的一句话主张是：**一个算子除了 kernel 还要交契约、选择、与编译器的接口、测试和交付；它的实现绑了什么，决定了它要多交什么，也决定了「用哪个实现」最早和最晚能在什么时候定。**

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 结论 |
|---|---|---|---|
| [01 算子的实现路线](/operator-implementation-routes.html) | 同一份契约有哪几种做法，各在什么时候选？手写的 kernel 怎样让 Python 调到？ | 五条路线：原语组合、编译器生成、图上按模式替换、直接手写、调外部库<br/>五条路线是两个维度：kernel 从哪来，怎样和前后的算子融合<br/>先问在不在热路径上，再看耗时由搬字节还是由运算量决定 | 三步逐步物化 16 次 ATen 调用、每元素 87 字节<br/>融成一个 kernel 7 字节，两个手写 kernel 11 字节<br/>GPU 上七种手写技术栈<br/>Python 入口三种：注册成 PyTorch 算子、直接调 Triton kernel、import 外部库的包<br/>只有 C++ / CUDA 写的或要带 schema 进编译图的，才注册 |
| [02 无状态小算子——RMSNorm、激活与 RoPE](/operator-from-requirement-to-delivery.html) | 什么都不绑的小算子怎么实现、怎么接？开不开编译时为什么选得不同？ | 六块骨架：算什么、最小实现、现有实现、怎么选、接进引擎、测试<br/>不开编译时手写 kernel 单点快；开编译时参考实现能被融合 | 两种舍入顺序得到 1.859375 和 1.8671875，差一格，都对<br/>bf16 容忍度 atol = 1e-3、rtol = 1.6e-2<br/>不开编译：`native` 8 个 kernel、36 字节，`vllm_c` 1 个、4 字节<br/>默认名单：不开编译 `["vllm_c", "native"]`，开编译 `["native"]`<br/>一个 PyTorch 算子五个部分<br/>`CustomOp` 构造时选一次方法，`vllm/` 下 46 个 |
| [03 低比特线性层](/low-bit-linear-layer-operators.html) | 为什么加载时就要定下 kernel？接进去要实现什么？ | 布局、重排函数、kernel 是一套<br/>选了 kernel 就定了布局，只能在重排之前选一次 | `qkv_proj` 4096 × 6144：bf16 约 50.3 MB，4 bit 约 12.6 MB<br/>九张候选表、110 个条目<br/>H100 选 Machete，A100、B200 选 Marlin<br/>四个方法：`is_supported`、`can_implement`、`process_weights_after_loading`、`apply_weights`<br/>mixed precision、int8、FP8 的表没有兜底，抛 `ValueError` |
| [04 attention 后端与 KV cache](/attention-backends-and-kv-cache-operators.html) | 为什么要整个后端一起换？一个后端交哪几样？ | 显存怎么排、谁来写、每步去哪里读，都要和 kernel 对得上<br/>三个类：声明、每步的元数据、写与读 | slot = 块号 × 块大小 + 块内偏移，补齐写 −1<br/>全模型一块缓冲区，每层一个 `[B, H, N, C]` 视图，六种物理布局<br/>Llama 3 8B 一个块在一层里占 256 KiB<br/>H100 默认 `FLASH_ATTN`，B200 默认 `FLASHINFER`<br/>一步 1 次 `build`、32 次写、32 次读<br/>`_cudagraph_support` 四个级别，全模型取最低 |
| [05 MoE 层](/moe-layer-operators.html) | 同时绑几样的算子，决定怎样拆成几次做？ | 拆成四段再拼<br/>构造时选专家实现，每步按 token 数查分块参数 | 4 个 token、4 个专家、top-2：8 次 FFN，全算 16 次<br/>排序版三个索引数组：`order`、`offsets`、`inv`<br/>17 个 prepare/finalize 类，`experts/` 下 44 个文件<br/>`is_supported_config` 14 项检查<br/>369 个调优 JSON，取最近的键<br/>加一种专家实现写九个方法 |
| [06 每步动态选择的算子——all-reduce 与采样](/per-step-selected-operators-all-reduce-and-sampling.html) | 每步才能定的选择写在哪里，代价是什么？ | 候选启动时建好常驻，每次调用按固定顺序逐个问<br/>判断只读元信息 | 每步 65 次 all-reduce，消息 8 KiB 到 64 MiB<br/>`CudaCommunicator` 8 个候选加一个兜底<br/>融合采样四个排除条件<br/>Gumbel 噪声由（seed，位置，token 编号）散列得到<br/>四项代价<br/>H100、TP = 4 时融合 all-reduce + RMSNorm 的上限是 256 个 token |
| [07 带反向的算子](/operators-with-backward.html) | 推理算子变成训练算子要多交什么？反向有哪几种写法？ | 多三样：反向、从前向留到反向的张量、能被原样重放<br/>写反向五种方式 | RMSNorm 原语写法建六个节点，多存一份和输入一样大的中间结果<br/>SwiGLU 三种写法每层 672、448、224 MiB，32 层 21、14、7 GiB<br/>重计算三条要求，前两条违反时不报错<br/>`gradcheck` 用 float64 |
| [08 训练特有的算子——融合优化器与有状态的 FP8](/training-only-operators-fused-optimizers-and-stateful-fp8.html) | 跨步的状态存在哪里，怎样进 checkpoint？ | 优化器状态大、约束在访存；FP8 状态小、约束多<br/>两类状态丢了都不报错 | 优化器状态是参数的两倍，Llama 3 8B 是 64.2 GB<br/>for-loop 9N 次运算，foreach 9 次调用，fused 2 次<br/>每个参数读写 80 字节对 28 字节<br/>默认不是 fused<br/>FP8 状态经 `get_extra_state` 进 checkpoint<br/>重计算、多卡、CUDA Graph 三条约束 |
| [09 算子的运行与排障](/operator-runtime-and-troubleshooting.html) | 一次调用实际落到哪个实现？出问题先查什么？ | 不开编译每次调用都选，开编译在编译时选一次<br/>排障先确认实际跑的是哪个实现 | 不开编译时 RMSNorm 一次调用经过六站，四个选择点<br/>CUDA 上 44 个模型架构默认不开编译<br/>13 个文件、18 个融合 pass 类<br/>不透明算子四项代价<br/>H100 默认 51 个捕获档位，超过 512 个 token 不用 CUDA Graph<br/>线性层、attention、MoE 选中了谁的日志都在 debug 级 |
| [10 多实现的选择与回退](/multiple-implementations-selection-and-fallback.html) | 各套选择机制为什么并存？评判一个选择层看什么？ | 绑的东西决定最早、最晚什么时候能定；执行方式再改写「每步定」<br/>四个条件：有序候选、能力自声明、必定成功的兜底、可解释 | 一次选择里的五个问题<br/>主表十一行，另有两套不选 kernel 的机制单列<br/>`RDNAHybridW4A16LinearKernel`、`TritonOrDeepGemmExperts`：候选内部共用一份权重，能在运行中切换<br/>没有一套机制四条全满足<br/>解量化兜底让 decode 的权重访存从约 1.07 ms 变成约 9.4 ms，约 8.8 倍<br/>`FusedMoEFactory` 56 个参数 |

Table: 各篇的核心问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、逐篇回顾](#二逐篇回顾) | 每篇的核心问题（照抄总纲的分章导读）、结论、必记、常见误解 |
| [三、贯穿全系列的几条线](#三贯穿全系列的几条线) | 绑什么与什么时候定、五条实现路线、每类算子多交什么、测试方法、状态，以及概念表 |
| [四、常见误区](#四常见误区) | 常见误区与事实 |
| [五、通关自测](#五通关自测) | A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 8 题、D 掌握判据与动手任务清单 |
| [六、下一步](#六下一步) | 相邻但没讲的主题，以及本系列在地图上的位置 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 算子的实现路线

**核心问题**：同一份契约有哪几种做法，各在什么时候选？手写的 kernel 有哪几种办法让 Python 调到，什么时候才需要把它注册成 PyTorch 算子？

**结论**：五种：原语组合、编译器生成、图上按模式替换、直接手写、调外部库。先用原语写参考实现，它总是要有的；不在每步都跑的热路径上的计算到此为止。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库。归一化、激活、量化这类带宽受限的小算子，开编译时交给编译器生成，因为融合比单点快重要；编译器生成的不够快，或者不开编译而这一段在热路径上，才手写。手写或库里的 kernel 打断了前后的融合时，再补一个融合 kernel，用融合 pass 按模式换进图，或在模型代码里直接调。Python 入口有三种：C++ / CUDA 写的 kernel 注册成 PyTorch 算子，按 `torch.ops.<命名空间>.<名字>` 调；Triton 这类 Python DSL 写的 kernel 本身就是 Python 对象，`kernel[grid](…)` 直接启动；外部库的 kernel 由它的 Python 包提供，import 后调。需要注册的只有两种情况：kernel 是 C++ / CUDA 写的；或者要让它带着 schema 出现在 `torch.compile` 的图里，编译器要知道它改写了哪个参数、输出什么形状，这时 Python 函数也要登记（vLLM 用 `direct_register_custom_op` 或 `torch.library.triton_op`）。

**必记**：

- 五条路线是两个维度：kernel 从哪来（原语、编译器生成、手写、外部库），以及怎样和前后的算子融合（编译器自动融、pass 在图上按模式替换、在模型代码里直接调融合算子）。「图上按模式替换」自己不产出 kernel，它把手写的或库里的融合 kernel 接回编译图。
- 「加残差 + RMSNorm + 静态 FP8 量化」在 T = 64 时：CPU eager 追踪到 16 次 ATen 调用，逐步物化 21.75 MiB；融成一个 kernel 1.75 MiB；两个手写 kernel 2.75 MiB。这些是按主体张量单次读写估算的读写量，不是实测。
- 调外部库交三样：一层薄封装、版本钉、能力声明。库里的 kernel 对编译器同样不透明。
- 技术栈按场景押注：vLLM v0.35.0 在 GPU 上用到 CUDA C++、CUTLASS、CuTe DSL、FlyDSL、Triton、TileLang、Helion 七种；NVIDIA 的核心路径用 CUTLASS / CuTe 系，大量融合算子交给编译器或 Triton 系。每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和能看懂它的人。
- Python 函数进编译图的三种样子：调库的函数用 `direct_register_custom_op` 登记成一个不透明节点；整个 attention 的前向包成一个不透明的 `unified_attention_with_output`；用 `torch.library.triton_op` 登记的 Triton kernel 对编译器可见。
- 判断一段计算走哪条：先问它在不在每步都跑的热路径上，再看耗时由搬多少字节决定（归一化、激活、量化）还是由运算量决定（矩阵乘、attention）。
- 五条路线都是算子级的；把整个模型导出给 TensorRT、ONNX Runtime 是整图级的另一类，vLLM 不走。

**常见误解**：「手写 kernel 一定比编译器生成的快」——只在它单独跑的时候成立；一个不透明的手写 kernel 会挡住编译器的跨算子融合，「快不快」要放到整张图上算，这笔账在[《无状态小算子——RMSNorm、激活与 RoPE》的第五章](/operator-from-requirement-to-delivery.html#五什么时候选哪种实现)。另一个：「Python 要调一个 kernel，先得把它注册成 PyTorch 算子」——Triton 写的 kernel 直接启动，`SwigluStepAndMul.forward_cuda` 用的 `_swiglustep_and_mul_kernel` 就没有注册。

原文：[《算子的实现路线》](/operator-implementation-routes.html)。

### 2. 无状态小算子——RMSNorm、激活与 RoPE

**核心问题**：vLLM 的 `RMSNorm` 层在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？

**结论**：走到哪个方法在构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `rms_norm` 时（开编译时的默认），任何平台都是 `forward_native`；启用时（不开编译时的默认），CUDA 是 `forward_cuda`，ROCm 是 `forward_hip`（基类里转调 `forward_cuda`），CPU 是 `forward_cpu`（基类里转调 `forward_native`）。`RMSNorm.forward_cuda` 只在批不变模式下调专门的 kernel，其余也转调 `forward_native`，所以三个平台最后都走到 `forward_native` 里的 `ir.ops.rms_norm`。默认值不同是因为开编译时有融合可做，不开时没有：不开编译时参考实现只能按原语逐个执行，`rms_norm` 是 8 个 kernel、每元素 36 字节，手写的 `vllm_c` 是 1 个 kernel、4 字节，单点快就是全部，默认名单是 `["vllm_c", "native"]`；开编译时参考实现的原语被替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节），若选 `vllm_c`，换进图的是不透明的外部调用，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。

**必记**：

- 这一类的两个特点：不绑权重布局、不绑跨步状态，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定。
- 「算对」的定义：每个元素与基准的差不超过 atol + rtol × 基准值。`[1, 2, 3, 4]` 一行的第三个元素，两种舍入顺序得到 1.859375 和 1.8671875，相差 bf16 的一格 0.0078125；bf16 的容忍度在 1.86 附近允许上下各 3 格。
- 最小实现就是参考实现：七行 PyTorch 原语，和 vLLM 里 `ir.ops.rms_norm` 的那一份相同。它是语义、兜底，也是开编译时交给编译器融合的原料。
- 现有实现五种：`native`（原语组合）、`vllm_c`（一行交给一个线程块的 CUDA kernel）、开编译时 Inductor 生成的 kernel、把加残差和量化做进去的手写融合 kernel、Oink 与 AITER 两个外部库。
- 例外：块量化的 FP8 模型在 H100 上自动打开手写的量化 kernel，`RMSNormQuantFusionPass` 随之打开，把融合补回来。v0.35.0 的 `LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调「激活 + 量化」的融合 kernel：融合正在从编译器 pass 挪进模型代码，代价是每个模型、每种硬件各写一份。
- 写一个算子要交六样：契约、实现、选择、与编译器的接口、测试、交付。`_C::rms_norm` 这个 PyTorch 算子由五个部分组成：schema、挂在 DispatchKey 上的实现、Fake 实现、测试与 `opcheck`、`.so` 与 wheel。一个 DispatchKey 只挂一个实现；只改写参数数据、不返回值的自定义算子可以不写 Fake 实现；stable ABI 让 `.so` 不随 PyTorch 版本重编。
- `CustomOp` 构造时选一次方法，前向里 0 次平台判断；v0.35.0 的 `vllm/` 下有 46 个这样的类。
- 测试：原语写的参考实现当基准，每个实现做四项比对（和参考实现比、经过选择与直接调用逐位相同、不支持的参数被拒绝、`weight` 为空等于全 1），H100 上参数化出 180 组；另有 `opcheck`。
- 同一类的激活与 RoPE：`SiluAndMul` 不经过 vLLM IR，`forward_cuda` 直接调 `_C.silu_and_mul`；`SwigluStepAndMul` 的 Triton kernel 直接启动、不注册；`GeluAndMulSparse` 和 RoPE 经过 IR。换一个同类的算子，公式、原语实现、kernel 换掉，「算对」的定义、开不开编译的那笔账、`CustomOp` 的接法、测试的做法都不变。
- vLLM IR 只留思想：拿一份原语写的参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。

**常见误解**：「kernel 写完、注册成 PyTorch 算子就算接进 vLLM 了」——模型代码不直接调 PyTorch 算子，还隔着按平台分方法的 `CustomOp`，而且开编译时默认整类停用、走原语。另一个：「两个实现的输出差一格，一定有一个错了」——两种舍入顺序都符合公式，所以契约里要有容忍度。

原文：[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html)。

### 3. 低比特线性层

**核心问题**：低比特线性层为什么必须在加载模型时就定下用哪个 kernel，运行中不能换？自己写一个低比特线性层 kernel 接进 vLLM v0.35.0，要实现哪几个方法，各在什么时候被调？

**结论**：因为每个 kernel 要求权重按它自己的方式排在显存里，而重排是不可逆的一次性操作。选中 kernel 之后，`process_weights_after_loading` 把 checkpoint 布局的权重（GPTQ 是沿输入维每 8 个 4 bit 数装一个 int32）排成这个 kernel 的布局：Marlin 排成 16 × 64 的 tile，Machete 按 64 × 128 的块预打包，Triton W4A16 改成沿输出维打包。之后显存里只有这一种布局，别的 kernel 读不了；想在运行中换，要么重新加载并重排，要么同时存两份（Llama 3 8B 的 4 bit 线性层权重一份约 3.5 GB）。选择只看形状、类型、`group_size` 等配置，不看权重数值，所以在构造层、权重还没读进来时就能做。要实现四个方法：`is_supported` 和 `can_implement(config)` 是类方法，选择函数遍历候选表时被调，各返回（能不能，不能的理由）；`process_weights_after_loading(layer)` 在权重加载完之后每层调一次；`apply_weights(layer, x, bias)` 每次前向被调。然后把类加进 `kernels/linear/__init__.py` 里对应的候选表，树外用 `register_linear_kernel` 追加到表尾。

**必记**：

- W4A16：4 bit 整数加每组一个 scale，对称量化存 q + 8（类型 `uint4b8`），`group_size` 是沿输入维多少个权重共用一个 scale；W8A8：权重和激活都是 int8 或 FP8，各带 scale，算子叫 scaled_mm。
- int8 和 FP8 哪个更准看激活的分布（K = 256、N = 64，整个张量一个 scale）：没有异常值时 int8 误差 0.0117、FP8 0.0383；前 2 个通道乘 50 之后 int8 变成 0.0502（23.14% 的激活被量化成 0），FP8 是 0.0258。
- 最小实现四步：解包、减偏置、乘 scale、矩阵乘。读错打包布局不报错，只是结果错。
- `qkv_proj` 的 `qweight`：GPTQ checkpoint 是 `(512, 6144)`，Marlin 是 `(256, 12288)`，Triton W4A16 是 `(4096, 768)`，字节数都是 12,582,912。
- 九张候选表共 110 个条目，专用的在前、通用的在后。同一个 GPTQ 4 bit checkpoint：H100 选 Machete（它要求算力正好是 90），A100 和 B200 选 Marlin。
- 表尾放了必定成功的兜底之后，排在它后面的候选自动选择轮不到（NVFP4 表里的 Humming）。
- 测试三类：重排和 Python 参考逐元素相等，矩阵乘和「激活 × 解量化后的权重」比，选择测期望的类名。

**常见误解**：「量化线性层就是先解量化成 bf16 再做普通矩阵乘」——真实 kernel 把解包、乘 scale 和矩阵乘合进内层循环，解量化后的权重不落显存；只有四种新格式的模拟实现才这样做。另一个：「候选都做不了会退回一个慢的实现」——W4A16、int8、FP8 的表里没有兜底，构造模型时就抛 `ValueError`。

原文：[《低比特线性层》](/low-bit-linear-layer-operators.html)。

### 4. attention 后端与 KV cache

**核心问题**：为什么换 attention 实现要整个后端一起换？一个后端要交出哪几样东西，各在什么时候被调用？

**结论**：因为 attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存，它对这块显存有四方面的假设，换 kernel 时这些假设都会变：形状与布局（K、V 拼在一个格子里、每个 head 内各一段、各一个平面，还是只有一个潜向量）、写入函数（必须按读取 kernel 认的排法写）、每步的元数据（FlashAttention 要调度表，FlashInfer 要压缩行格式的块号表和提前 `plan` 好的 wrapper，FlexAttention 要掩码）、对 CUDA Graph 的支持程度。KV cache 启动时按选中后端的要求分配一次，运行中不能改。一个后端交三个类：`AttentionBackend` 的子类只有类方法，声明能力并对 KV cache 提要求，在层构造时的选择和启动时的 KV cache 规划里被调；`AttentionMetadataBuilder` 的子类每组配置相同的层一个实例，每步在模型前向之前被调一次 `build`；`AttentionImpl` 的子类每层一个实例，每步被调一次 `do_kv_cache_update` 和一次 `forward`。

**必记**：

- 四个名词：block、块大小、`block_table`（请求的第几块是哪个物理块）、`slot_mapping`（本步每个 token 写到哪个 slot）。slot = 块号 × 块大小 + 块内偏移。
- v0.35.0 的约定：全模型一块缓冲区，每层是它上面的一个视图，逻辑形状 `[B, H, N, C]`，物理布局六种之一、全模型统一；后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
- 选择发生在 `Attention.__init__`：输入只有配置（`AttentionSelectorConfig` 的 19 个字段），平台给优先级表，每个后端的 `validate_configuration` 说行不行，取最靠前的合格者。一个都不合格或指定的不合格，都是 `ValueError`，没有兜底。
- CUDA Graph 的三条约束：每步变化的张量只能原地改写内容；补齐的行不能影响结果；`forward` 里不能有随数据变的 Python 分支，看数据才能定的事放进 `build`。
- 正确性测试：和连续历史上的参考实现比，块号打乱，默认 `atol` = `rtol` = 1e-2。

**常见误解**：「`--attention-backend` 换掉的只是算 attention 的那个 kernel」——连每步准备参数的代码、能接受的 KV cache 块大小和数据类型、对 CUDA Graph 的支持程度一起换。另一个：「指定的后端用不了会退回自动选择」——CUDA 上直接抛 `ValueError`。

原文：[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)。

### 5. MoE 层

**核心问题**：一个 MoE 层同时绑着专家权重的布局、跨卡通信方式和本步的 token 数，「用哪个实现」这个决定是怎样拆成几次做的，各在什么时候做？要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？

**结论**：拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend` 选出一个专家类，用到的是构造时就知道的东西：量化格式、平台和 GPU 型号、并行配置与跨卡通信方式。权重加载之后按选中的后端转换布局，`make_moe_kernel` 把 prepare/finalize 和专家对象拼成 `FusedMoEKernel`，专家实现从此不能再换。第二次在每一步：`TritonExperts.apply` 按本步 token 数调 `try_get_optimal_moe_config` 取分块参数，顺序是覆盖值、用户目录、`configs/` 下的调优 JSON（取最近的键）、默认配置；每步的决定只能在不改变权重摆法和激活格式的范围内做。加一种专家实现：写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`；登记在 `fused_moe/oracle/` 下对应量化格式的文件里：后端枚举、`backend_to_kernel_cls`、候选表的位置、`--moe-backend` 名字的映射。

**必记**：

- 四段：路由、prepare、专家计算、finalize，prepare 和 finalize 由同一个类实现。fused 指把（token，专家）对按专家排序，让一个 kernel 做完所有专家的矩阵乘。
- 两段能不能拼，看三样：同为 Modular 或 Monolithic、激活格式（`Standard`、`BatchedExperts`、`PaddedStandard`）、专家类的 `_supports_parallel_config`。分段之后组合数从相乘变成相加。
- 现有专家实现差在三处：排序结果只交索引（Triton、Marlin）还是拷成连续缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法；加权求和在专家段做还是交给 finalize。
- `--moe-backend` 指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错。
- 没找到调优文件时用默认配置并打一条警告，结果正确、可能更慢。开了 CUDA Graph 时每步的决定只在捕获时执行，token 数是捕获尺寸。
- 组合测试和逐专家循环的参考实现比，bf16、FP8、INT8 的容忍度是 3e-2。

**常见误解**：「MoE 层每步都在换实现」——专家实现构造时就定死了，每步换的只是分块参数这类不改变权重摆法的东西；`TritonOrDeepGemmExperts` 能每步切换，是因为两个实现吃同一份权重。

原文：[《MoE 层》](/moe-layer-operators.html)。

### 6. 每步动态选择的算子——all-reduce 与采样

**核心问题**：all-reduce 和采样为什么不能像线性层、attention 那样在启动时就定下实现？每步才能定的选择写在哪里，代价是什么？

**结论**：线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端要求分配的 KV cache），启动时就有，定了之后换不了。all-reduce 和采样绑的是本步输入的属性：一次 all-reduce 的最优实现取决于消息字节数，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB；融合采样能不能用取决于这一批里有没有贪心请求、带 seed 的请求、要处理后 logprobs 的请求。这些每步都在变。所以选择写在调用路径上：all-reduce 是 `CudaCommunicator.all_reduce` 里按固定顺序排的一串 `if`，每个候选用自己的 `should_*` 方法回答接不接；采样是 `Sampler.sample` 里的 `fused_sampler_eligible`，四个条件任一成立就不走融合采样。代价四项：每步多几次 Python 里的判断；所有候选的缓冲区都要在启动时建好并常驻；同一个请求的结果可能随拼批对象而变；测试矩阵变大。

**必记**：

- 两级结构：启动时把这台机器上不可能用的候选排除，存成布尔值；每次调用在剩下的里面按输入选。顺序就是优先级，适用范围窄的排在前面。
- 三类数据通路：直接读对方显存（固定开销最小）、交换机多播（大消息带宽高，要 NVSwitch）、NCCL（什么都接）。
- 单机 H100、TP = 4、默认开关、不开编译：64 个请求的 decode（512 KiB）走 FlashInfer，一步 8192 个 token 的 prefill（64 MiB）走 pynccl。
- 融合采样的四个排除条件：没有任何请求开 top-k 或 top-p；有请求要处理后的 logprobs；有请求的 temperature 是 0；有请求显式带了 `seed`。一批的选择全批一起定。
- Gumbel kernel 的噪声由（seed，位置，token 编号）散列得到，结果和 batch 里有谁无关；融合采样 kernel 的随机数不受每请求的 seed 控制。两条路统计等价，逐次的 token 可能不同。
- all-reduce 在 CUDA Graph 里，判断只在捕获每张图时走一遍，所以 `should_*` 只能依赖形状、dtype、卡数、拓扑；采样在图外，每步都判断。开编译时融合 pass 按 token 数范围决定换不换。

**常见误解**：「每步才定就是每步都真的走一遍判断」——开了 CUDA Graph 后 all-reduce 的判断变成每个捕获尺寸走一次。另一个：「带 seed 的请求只影响它自己」——只要有一个请求带 seed，整批都从融合采样换到分步采样。

原文：[《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html)。

### 7. 带反向的算子

**核心问题**：把一个只有前向的 RMSNorm 变成能训练的算子，要多交哪几样东西？反向有哪几种写法，各在什么时候选？

**结论**：多交三样。一是反向：给定损失对输出的梯度，算出对 `weight` 和对 `x` 的梯度，以一条求导规则或一个 `backward` 的形式交出。二是为反向保存的张量：`x`、`weight` 和每行的 $$r$$，为了不在反向重算 $$r$$，前向通常多返回它作为第二个输出；保存的是前向那块内存的引用，要一直占到反向，所以算子不能原地改写被保存的张量。三是可重放：打开重计算时这一段前向会被执行两遍，算子的随机数要从可恢复的生成器取，前向不能有只该发生一次的副作用。写法五种：前向能用原语拼出来、保存量和 kernel 数都可接受时，什么都不写；算子要进 PyTorch 主仓库时，写 `derivatives.yaml` 的一条规则；原语版多存了中间结果、或反向 kernel 太多、而编译器又解决不了时，写 `torch.autograd.Function`；前向是外部 kernel、并且要让编译器和导出工具把它当成一个有 schema 的算子时，用 `torch.library.custom_op` 加 `register_autograd`，它只接受函数式的算子；反向的几次读写值得合并时，把后两种的 `backward` 换成一个手写的融合 kernel。

**必记**：

- 在 `x = [1, 2, 3, 4]`、`w = [1, 0.5, 1.7, 1]`、`g = [1, 0, -1, 2]` 上，对 `x` 的梯度是 `[0.317679, -0.094938, -0.763159, 0.540419]`，有限差分给出同样的数。
- autograd 图：前向每调一次可求导的算子建一个节点，`_saved_*` 是保存的张量，反向走过节点后释放。峰值在前向刚结束、反向刚开始的那一刻。
- Llama 3 8B、8192 个 token：一个 [8192, 14336] 的 bf16 张量是 224 MiB；SwiGLU 的原语写法存三个，`SwiGLUFunction` 只存输入，再打开 `fp8_input_store` 减半。
- 省法四种：只存输入、存低精度（动了反向的数值）、卸载到 CPU（要和计算重叠）、整段重计算（这一段必须能重放）。
- `torch.utils.checkpoint` 默认只恢复 CPU 和当前设备的默认 RNG 状态，只比两遍张量的形状；Megatron-LM 为命名的 RNG 状态自己写了 `CheckpointFunction`，Transformer Engine 为 FP8 的 scale 在重算前换回旧值。
- 验收：`gradcheck` 查公式，`opcheck` 的 `test_autograd_registration` 查登记，随机算子再加「同一个种子，开、关重计算比梯度」。

**常见误解**：「`gradcheck` 过了，这个训练算子就对了」——它只查公式；保存量决定显存够不够，可重放决定重计算之后梯度还对不对，这两样出了错程序不会报。

原文：[《带反向的算子》](/operators-with-backward.html)。

### 8. 训练特有的算子——融合优化器与有状态的 FP8

**核心问题**：优化器的一步和 FP8 的缩放系数，状态各存在哪里，怎样进 checkpoint？PyTorch 的 AdamW 有三种实现，它们各把一步变成多少次算子调用、读写多少字节，没有指定时默认用哪种？

**结论**：优化器的状态是每个参数张量一份 `exp_avg`、`exp_avg_sq` 和一个标量 `step`，存在优化器对象的 `self.state[p]` 字典里，第一次 `step()` 时才创建；它经 `optimizer.state_dict()` 进 checkpoint，键是参数的序号。FP8 delayed scaling 的状态是每个 Transformer Engine 模块的 `scale` 和 `amax_history`，存在模块的 `fp8_meta` 字典里，第一次在 FP8 上下文里前向时才创建，所以不能登记成 buffer；它经 `get_extra_state()` 连同配方一起 pickle 成一个 `uint8` 张量，以 `<模块路径>._extra_state` 为键进 `state_dict`。三种实现：for-loop 对每个参数张量做 9 次运算，N 个张量 9N 次，每个参数读写 80 字节（float32）；foreach 每个（设备，类型）组 9 次 `torch._foreach_*` 算子调用，读写量不变，另有一份和全部参数一样大的临时张量；fused 每组 2 次调用，每个参数读写 28 字节，配合 `GradScaler` 时 32 字节。`fused`、`foreach` 都不指定时不会选 fused：参数在 `cuda`、`xpu`、`mtia` 等设备上时用 foreach，否则（包括 CPU）用 for-loop。

**必记**：

- Llama 3 8B 有 291 个参数张量、8,030,261,248 个参数；参数、梯度、$$m$$、$$v$$ 四份 float32 共 128 GB，其中优化器状态 64.2 GB。
- `_fused_adamw_` 是张量列表上的原地算子，schema 里 `Tensor(a!)[]` 标出会被写的列表；一次调用在 CUDA 上按块分批成多次 kernel 启动。
- torchtitan 的配置项默认 `"fused"`；Megatron-LM 按 `import` 是否成功在 Transformer Engine、Apex、PyTorch 之间回退，退到 PyTorch 时没有传 `fused`，走的是 foreach。
- delayed scaling 用历史的 amax 定这一步的 scale：前向只读 scale、只写历史第 0 行；退出 autocast 时归约 amax、更新 scale、滚动历史。`Linear` 前向的状态是 `scale` [3]、`amax_history` [L, 3]，反向是 [2]、[L, 2]。
- 三条约束：重计算时第二遍前向要换回第一遍之前的状态（所以要用 Transformer Engine 自己的 `checkpoint`）；多卡时默认把 amax 在组内取最大；CUDA Graph 下状态地址不变、更新放在回放之外。
- 状态的四个问题：存在哪里、谁在什么时候更新、怎样进 checkpoint、一段前向被重放时怎么办。

**常见误解**：「`torch.optim.AdamW` 在 GPU 上默认就是 fused」——默认是 foreach，fused 必须显式传。另一个：「checkpoint 里少了状态，加载会报错」——两类状态都有合法的初值，丢了不报错，只是恢复后的训练和不中断的不一样。

原文：[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)。

### 9. 算子的运行与排障

**核心问题**：vLLM v0.35.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？线上的一个算子结果不对或者变慢了，按什么顺序查？

**结论**：不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`；按优先级表 `["vllm_c", "native"]` 从前往后问，选出 `vllm_c`；`vllm_c` 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher；最后启动 `csrc/layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，IR 算子被记成图节点，`VllmIRLoweringPass` 查同一张优先级表选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。排查顺序：起不来先按启动报错的类型定位；在运行的，先确认出问题的算子实际跑的是哪个实现（带 `VLLM_LOGGING_LEVEL=DEBUG` 看日志，构造时选的读层对象上的属性，每步才选的对照判断条件，最后用 profiler 核对实际启动的 kernel）；之后固定输入和优先级，先单关 CUDA Graph，再与 eager 对照，把问题分到捕获回放、编译路径或 kernel 本身。

**必记**：

- 同一块 H100 上，两种运行方式默认跑的不是同一个 RMSNorm kernel：不开编译是手写的 CUDA kernel，开编译是 Inductor 生成的 Triton kernel。v0.35.0 在 CUDA 上给 44 个模型架构默认打开另一种 CUDA Graph 分段方式、把编译模式设成 `NONE`，它们走的是不开编译时的 `custom_ops` 和优先级表。
- Llama 3 8B 一步做 65 次 RMSNorm：第一层入口那次不带残差，其余 64 次带残差，用的是另一个 IR 算子 `fused_add_rms_norm`。
- RMSNorm 一次调用上的四个选择点：`CustomOp` 构造时按平台选方法、批不变开关、IR 优先级表、PyTorch Dispatcher 按设备。
- 编译器对一个算子有两个相反的要求：看得见原语才能融合，又要一个能整体替换的节点让融合 pass 匹配。
- vLLM 自己的融合 pass 补的是 Inductor 做不到的三类：一边是不透明的手写算子、一边是通信、一边是引擎私有的状态。默认配置下，单卡 bf16 的 Llama 一个融合 pass 都不开。
- 融合有三种来源，确认办法各不相同：编译器生成的看 profiler 里 `triton_` 开头的 kernel；融合 pass 换的看 debug 日志里的 `fusion pass matches` 和各 pass 的 `Replaced N patterns`，命中编译缓存时没有这些日志；模型代码里写的看调用点查表查到了什么。
- 不透明算子四项代价：融合断开、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物。
- 默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切口也是融合的边界。
- 四类症状各修在一层：起不来，修交付或实现的签名；选错或回退，修配置或能力声明；数值超出容忍度，修 kernel；变慢，先看是不是回退、融合没发生或缓存键变了。

**常见误解**：「日志里没有跳过记录，说明选中的就是首选实现」——跳过日志只能证明某个实现没接这组参数，不能从没有日志推断选中了谁；最后的依据是 profiler 里实际启动的 kernel。

原文：[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 10. 多实现的选择与回退

**核心问题**：一个 W4A16、group size 128 的线性层在 H100 上是怎样选到 kernel 的，候选全都不能做时会发生什么？评判一个选择层看哪些条件？vLLM 的各套机制各满足了几条？

**结论**：构造这一层时，量化方法类把它的形状和量化参数装成一份配置（权重类型 `uint4b8`、bf16 激活、group size 128、无 zero point），`choose_mp_linear_kernel` 沿 CUDA 的七个候选依次检查：类名在 `VLLM_DISABLED_KERNELS` 里的跳过，`is_supported` 不过的跳过，再调 `can_implement(config)`，第一个返回真的被选中。H100 上先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受；权重加载后被重排成 Machete 的布局，之后不能换。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退。评判一个选择层看四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力；表尾有一个必定成功的实现；选择结果可解释、可观测。v0.35.0 里没有一套四条全满足：已弃用的 IR 优先级表满足前三条；低比特线性层和 MoE 的 oracle 有表和能力声明，但部署者只能删候选或指定一个，mixed precision 等几张表没有兜底，成功时丢弃拒绝理由；attention 后端的理由最完整但都在 debug 级，没有兜底；all-reduce 和采样有兜底，每次调用选了谁却没有记录；`CustomOp` 只有平台到方法的固定映射。

**必记**：

- 一次选择里的五个问题：候选在哪登记、谁判断能不能做、几个都能做时取谁、全都不能做怎么办、怎么知道选了谁。
- 绑的东西给出最早、最晚的界限：候选实现各要一份互不兼容的持久布局的三套（线性层 kernel、attention 后端、MoE 专家实现）最晚在构造或加载时定；绑本步属性的三套（all-reduce、采样、MoE 的分块参数）最早到调用时才能定；什么都不绑的（`CustomOp`、vLLM IR）哪个时间点都行；融合 pass 绑图里相邻的算子模式，在编译时定。一项选择只要改写了别的数据，就只能做一次，除非几个实现读的是改写后的同一份。
- 看的是候选之间是否共用同一份持久布局，不是算子有没有持久布局：ROCm 上的 `RDNAHybridW4A16LinearKernel` 把 4 bit 权重只存一份，每次调用按激活的行数在 HIP 的 skinny GEMM 和 Triton kernel 之间切换；`TritonOrDeepGemmExperts` 每步把同一对 `w1`、`w2` 交给 DeepGEMM 或 Triton。两者都把切换做在一个候选的内部，构造时照常只选一次。
- 主表十一行，每行写绑什么、什么时候定、结果存在哪和改写了什么、能否在运行中换；`PluggableLayer` 换整个层的类，按硬件分开的模型目录换整个模型的实现，它们不选 kernel，单列一张表。
- 执行方式会改写「每步定」：回放 CUDA Graph 时，all-reduce 和 MoE 的查表每个捕获尺寸定一次；token 数不超过 `max_token_num` 的编译范围里，all-reduce 与 RMSNorm 在编译时就换成了融合 kernel；采样在图外，每步都判断。
- Megatron-LM 的优化器在导入时选定，原因是依赖探测（三级 `try` / `except ImportError`），和绑什么无关。
- 有兜底的都是不绑布局的；绑互不兼容持久布局的三套都没有兜底。
- vLLM IR 满足前三条仍被弃用：四个条件评的是选择层做得好不好，不评这里该不该有一层。
- 回退：越细、越频繁、越属于正常工况，越应该静默并留下计数；越粗、越一次性、越违背部署者意图，越应该报错或大声告警。
- 整层算子只在结构稳定且收益显著的地方做；原语和复合算子的回退最便宜，原图就是回退。
- 判断一处选择是否越层的三个问题：部署者能不能不改代码换掉它，结果能不能在日志里看到，加新实现要不要改调用方。

**常见误解**：「好的选择层一定要有兜底」——解量化兜底会让 Llama 3 8B 每个 decode 步的权重访存下限变成约 8.8 倍，启动时报错、让部署者换格式或换硬件，比带着这个延迟上线好。另一个：「权重按 kernel 重排过的算子，运行中都换不了实现」——两个 kernel 读同一份布局时可以换，`RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts` 就是这样做的。

原文：[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

## 三、贯穿全系列的几条线

各篇里有五条线反复出现：绑什么决定什么时候定、五条实现路线、每类算子多交什么、拿参考实现当基准的测试、状态。下面每条落成一张表，最后是概念表。

### 1. 绑什么，决定什么时候定

总纲的[分类表](/operator-development-from-kernel-to-engine.html#这些算子为什么不能用同一套办法接)按「绑什么」给各类算子排了时间点。[《多实现的选择与回退》的主表](/multiple-implementations-selection-and-fallback.html#2-主表选-kernel-或实现的十一行)把各套机制放进同一张表；下表的「绑什么」「什么时候定」两列照抄主表，再加两列后果，并补上主表之外的带反向的算子：

| 算子（机制） | 绑什么 | 什么时候定 | 结果存在哪 | 运行中能换吗 | 没被选中的实现占资源吗 | 详见 |
|---|---|---|---|---|---|---|
| RMSNorm、激活、RoPE（`CustomOp`） | 不绑 | 构造层时 | 层对象的 `_forward_method`，一个方法引用 | 原理上能；机制只在构造时选一次 | 不占 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#9-customop-的机制注册构造时选方法调用) |
| RMSNorm、RoPE 等五个算子（vLLM IR 的优先级表，已弃用） | 不绑 | 装表在 worker 启动时<br/>选择在编译时；不开编译则每次调用 | `IrOp._priority_impls`，每个算子进程内一份 | 能：不开编译时每次调用都沿表重选 | 不占 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-ir-优先级表怎样决定用哪个实现) |
| 低比特线性层 | 各 kernel 互不兼容的权重布局 | 构造层时选<br/>权重加载后按选中的 kernel 重排 | 层上的 `quant_method.kernel`，和重排过的权重 | 不能：换 kernel 要重排权重<br/>候选内部共用一份权重的可以：`RDNAHybridW4A16LinearKernel` | 不占 | [《低比特线性层》](/low-bit-linear-layer-operators.html#五什么时候选哪种) |
| attention 后端 | 各后端互不兼容的 KV cache 布局与块大小<br/>每步的元数据 | 构造 attention 层时，结果按配置缓存 | `Attention.attn_backend` 与 `Attention.impl`，和按它的要求分配的 KV cache | 不能：换后端要重新分配 KV cache | 不占 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html#五什么时候选哪种后端) |
| MoE 层，第一次 | 各专家实现互不兼容的专家权重布局<br/>跨卡通信方式 | 构造时选专家实现<br/>权重加载后转换、拼装 | 层上的 `quant_method.moe_kernel`，和转换过的专家权重 | 不能：换专家实现要重新转换权重<br/>候选内部共用一份权重的可以：`TritonOrDeepGemmExperts` | 不占 | [《MoE 层》](/moe-layer-operators.html#六构造时的决定选专家实现) |
| MoE 层，第二次 | 本步的 token 数 | 每步：专家实现的 `apply` 开头查分块参数<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存 | 能：下一步重新查 | 不占 | [《MoE 层》](/moe-layer-operators.html#七每步的决定按-token-数查分块参数) |
| all-reduce | 本步消息的大小 | 启动时建候选<br/>每次调用走判断链<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存 | 能：各候选读写同一个普通张量 | 占：每个候选的缓冲区常驻 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html#五什么时候选哪种all-reduce) |
| 采样 | 本步这一批请求的采样参数 | 启动时探测<br/>每步判断 | 不存 | 能：两条路读同一份 logits | 几乎不占 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html#十vllm-的采样实现与每步的选择) |
| 编译期的融合 pass | 图里相邻的算子模式 | 编译时，每个 token 数范围一次 | 编译出的图，进编译缓存 | 不换：改了开关，缓存失效后重新编译 | 不占 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#五vllm-的融合-pass) |
| 带反向的算子 | autograd 图里为反向保存的张量 | 每次前向时建图 | 图上的节点，一次反向后释放 | 换实现会改变保存量 | 不占 | [《带反向的算子》](/operators-with-backward.html#四写反向的五种方式) |
| 优化器实现（PyTorch） | 不绑：三种实现读写同一份状态 | 构造优化器时传参<br/>都没传时每次 `step` 判断，结果不变 | `param_groups` 里每组的 `foreach`、`fused` | 原理上能：状态不用转换 | 不占 | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html#4-没有指定时默认用哪种) |
| 优化器实现（Megatron-LM） | 不绑；按环境里装了哪些库探测 | 导入 `megatron.core.optimizer` 时 | 模块里 `Adam` 这个名字指向的类 | 进程内不换：导入只执行一次 | 不占 | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html#2-megatron-lm按导入是否成功在三个库之间回退) |

Table: 各类算子绑什么、什么时候定，以及定了之后的后果

**说明**：

- 「运行中能换吗」一列为「不能」的三行，正是选择之后改写了别的数据的三行：重排过的权重、按后端要求分配的 KV cache、转换过的专家权重。决定它们的是候选之间是否共用同一份持久布局：`RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts` 内部的两个实现读同一份权重，所以能在运行中切换（[「绑的东西决定最早、最晚什么时候能定」](/multiple-implementations-selection-and-fallback.html#1-绑的东西决定最早最晚什么时候能定)）；
- 执行方式会改写「每步定」：回放 CUDA Graph 时图内的 all-reduce 和 MoE 查表变成每个捕获尺寸定一次，开编译时 all-reduce 与 RMSNorm 的融合按 token 数范围在编译时定，采样在图外仍每步判断（[「执行方式会改写「每步定」的时间点」](/multiple-implementations-selection-and-fallback.html#12-执行方式会改写每步定的时间点)）；
- Megatron-LM 那一行的时间点不是由「绑什么」决定的：它定在导入时，是因为选法是探测依赖库；
- 候选在哪登记、谁声明能力、部署者怎样覆盖、选不到时怎样、结果怎样观测，逐机制的比较在[《多实现的选择与回退》的第四章](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足的四个条件)。

### 2. 五条实现路线在各类算子上的样子

[《算子的实现路线》](/operator-implementation-routes.html#二五条实现路线)用「加残差、RMSNorm、量化」三步建立了五个名字。五条路线其实是两个维度：kernel 从哪来（原语、编译器生成、手写、外部库），以及怎样和前后的算子融合（编译器自动融、pass 在图上按模式替换、在模型代码里直接调融合算子）。后面每一篇的「现有几种实现」都能按这五个名字归类：

| 算子 | 原语组合 | 编译器生成 | 图上按模式替换 | 直接手写 | 调外部库 |
|---|---|---|---|---|---|
| RMSNorm（加残差、量化） | `native`：参考实现的一串原语 | 开编译时的默认：Inductor 生成 Triton | `RMSNormQuantFusionPass` 换成融合 kernel | `vllm_c` 的 `_C.rms_norm` | ROCm 上的 AITER<br/>Blackwell 上的 Oink 插件<br/>Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant` |
| 低比特线性层 | 四种新格式的模拟实现：解量化成 bf16 再做普通矩阵乘 | 无 | 无 | Marlin、Machete、ExLlama、CUTLASS scaled_mm（`csrc/quantization/`）<br/>Triton W4A16<br/>CPU WNA16 | PyTorch 的 `torch._scaled_mm`<br/>FlashInfer、DeepGEMM、Conch、Humming、AITER |
| attention | 测试里连续历史上的参考实现 | 无 | RoPE + KV 写入、attention + 量化的融合 pass（默认切图方式下做不了） | `TRITON_ATTN`：读写都用 Triton 写 | `FLASH_ATTN`<br/>`FLASHINFER`<br/>`ROCM_AITER_FA`<br/>`FLEX_ATTENTION`：PyTorch 自带的 `flex_attention` 加掩码 |
| MoE 专家计算 | 测试里逐专家循环的 `torch_experts` | 无 | 无 | Triton 的 `fused_moe_kernel`<br/>vLLM 的 CUTLASS 分组矩阵乘<br/>Marlin | DeepGEMM<br/>FlashInfer TRT-LLM<br/>AITER |
| all-reduce | 无 | 无 | 开编译时 all-reduce + RMSNorm 换成 FlashInfer 的融合 kernel | vLLM custom all-reduce | NCCL（pynccl）<br/>PyTorch 对称内存<br/>FlashInfer<br/>AITER |
| 采样 | 无 | 无 | 无 | Triton 过滤 + Gumbel kernel<br/>CPU 的采样 kernel | `flashinfer_sample` |
| 带反向的算子 | 什么都不写，原语自动求导 | 开 `torch.compile`，前向反向一起被融合 | 无 | `torch.autograd.Function` 或 `custom_op`，再套前向反向各一个融合 kernel | Transformer Engine 的 `nvte_rmsnorm_fwd`、`nvte_rmsnorm_bwd` |
| AdamW | for-loop、foreach | 无 | 无 | PyTorch 的 `_fused_adamw_` | Transformer Engine 的 `FusedAdam`、Apex |

Table: 五条实现路线在各类算子上的对应（「无」表示各篇没有讲到这种做法）

**说明**：

- 「编译器生成」一列只在两行有内容：编译器能生成的是逐元素和规约这类带宽受限的小算子；矩阵乘、attention、MoE 专家计算贴着硬件代际，靠手写和外部库；
- 「原语组合」一列在每一行都以某种形式存在，哪怕只在测试里：它是语义和对拍的基准。attention 和 MoE 在运行时没有原语写的兜底，所以这两类选不到实现时只能报错；
- 「图上按模式替换」只出现在算子的边界上：RMSNorm 和量化之间、all-reduce 和 RMSNorm 之间、RoPE 和 KV 写入之间。它补的是不透明调用打断的融合。

### 3. 每类算子在 RMSNorm 的基础上多交什么

[《无状态小算子——RMSNorm、激活与 RoPE》的第九章](/operator-from-requirement-to-delivery.html#九别的算子多交什么)列了一张「多交什么」的表。后面各篇把每一行兑现成具体的接口：

| 算子 | 绑什么 | 在 RMSNorm 的基础上多交的 | 兑现成的接口 | 详见 |
|---|---|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式<br/>加载后重排权重<br/>声明能处理哪些格式和位宽 | 量化方法类把 checkpoint 归一成约定的布局<br/>`process_weights_after_loading`<br/>`is_supported`、`can_implement` | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| attention 后端 | 跨步存在的 KV cache | KV cache 的形状<br/>每步的写入和读取<br/>每步的元数据<br/>CUDA Graph 下哪些东西不能变 | `customize_spec`、`supported_kv_cache_layouts`<br/>`do_kv_cache_update`、`forward`<br/>`AttentionMetadataBuilder.build`<br/>`_cudagraph_support` | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 各段的接口<br/>各段怎样拼装<br/>按 GPU 型号调好的分块参数 | 六个能力声明加 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`<br/>激活格式与 `make_moe_kernel`<br/>`configs/` 下的调优 JSON 与默认配置 | [《MoE 层》](/moe-layer-operators.html) |
| all-reduce、采样 | 本步的消息大小、请求参数 | 每个实现一个「这个输入我接不接」的判断 | 启动时的 `disabled` 与每次调用的 `should_*`<br/>`fused_sampler_eligible` | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 带反向的算子 | 为反向保存的张量 | 反向怎么算<br/>保存哪些张量<br/>重计算时能否原样重放 | 求导规则或 `backward`<br/>`save_for_backward` 或 `setup_context`，前向多返回 $$r$$<br/>随机数从可恢复的生成器取 | [《带反向的算子》](/operators-with-backward.html) |
| 训练特有的算子 | 跨步的状态 | 状态存在哪里<br/>谁在什么时候更新<br/>怎样进 checkpoint<br/>被重放时怎么办 | `self.state[p]` 与 `state_dict()`<br/>`fp8_meta` 与 `get_extra_state()`<br/>重计算前换回旧状态 | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html) |

Table: 各类算子多交的东西与兑现成的接口

**说明**：表里每一行，「绑什么」决定了「多交什么」。RMSNorm 交的六样（契约、实现、选择、与编译器的接口、测试、交付）每一行都还要交，表里列的是在此之上多出来的。

### 4. 参考实现当基准的测试

每一篇的「测试与验收」都是同一个做法：拿一份慢而简单的实现当基准，被测实现按容忍度和它比，再单独确认运行时真的选中了它。

| 算子 | 和谁比 | 容忍度 | 这类算子特有的测试 | 怎样确认选中了谁 |
|---|---|---|---|---|
| RMSNorm | 原语写的参考实现 `native` | bf16：atol = 1e-3、rtol = 1.6e-2 | 经过选择与直接调用逐位相同<br/>`opcheck` | 实例的 `_forward_method`<br/>`ir.ops.rms_norm.get_priority()` |
| 低比特线性层 | 重排：Python 写的参考重排<br/>矩阵乘：激活 × 解量化后的权重 | 重排逐元素相等<br/>矩阵乘较宽，各测试不同（Marlin 的相对误差小于 0.04） | 重排单独测<br/>选择测试断言类名 | debug 日志<br/>每层的 `quant_method.kernel` |
| attention 后端 | 连续历史上的参考实现 | 默认 atol = rtol = 1e-2 | 写入 kernel 单独测，逐元素相等<br/>块号打乱<br/>选择测试 | debug 日志<br/>打印模型看 `backend=` |
| MoE 层 | 逐专家循环的 `torch_experts` | bf16、FP8、INT8：atol = rtol = 3e-2 | prepare/finalize 与专家类两两配对的组合测试 | debug 日志<br/>每层的 `quant_method.moe_kernel` |
| all-reduce | 直接相加 | 不量化的实现逐位相等（rtol = 0、atol = 0） | CUDA Graph 内外各测一遍<br/>`should_*` 作为纯函数单独测边界 | 启动日志只列可用的候选<br/>某一次走了谁要拿消息大小对判断链 |
| 采样 | 过滤：各实现互相比<br/>抽样：理论分布 | 确定的部分逐位比<br/>随机的部分做分布检验 | 同一个（seed，位置）可复现<br/>概率为 0 的 token 从不出现 | 启动日志<br/>看这一批有没有触发排除条件 |
| 带反向的算子 | 有限差分（`gradcheck`）<br/>反向 kernel 另和原语版比 | 在 float64 下比解析梯度与有限差分 | `opcheck` 查登记<br/>开、关重计算比梯度 | 训练框架的后端与配置开关 |
| 优化器 | 单张量循环版，逐步比参数和状态 | float64 下逐步一致 | 存、读、再走一步<br/>只恢复参数时应当不一致 | profiler 的 `Optimizer.step#…` 区间里的算子 |
| 有状态的 FP8 | 手算的 amax 序列 | 逐步比 scale 和历史的每一行 | 存、读、再走一步<br/>开、关重计算比梯度 | 模块的 `fp8_meta["recipe"]`<br/>scale 是否离开初值 1 |

Table: 各类算子的参考实现、容忍度与特有的测试

**说明**：

- 容忍度随算子变宽：RMSNorm 只有一次规约，矩阵乘是几千项的累加，MoE 层串了两次矩阵乘和一次激活。容忍度宽意味着查不出小错，所以能精确比的部分（权重重排、KV 写入、过滤）都单独拿出来用逐元素相等测；
- 「测试过了」和「线上用的是它」是两件事。构造时选的读层对象，每步才选的对照判断条件，最后的依据是 profiler 里实际启动的 kernel。

### 5. 状态：从无状态到跨迭代的状态

把各篇里出现的状态按存活时间排开：

| 状态 | 出现在哪类算子 | 多大 | 活多久 | 进 checkpoint 吗 | 给算子带来的约束 |
|---|---|---|---|---|---|
| 没有 | RMSNorm、激活 | 0 | | | 输出只由这一次的输入决定，换实现不用动别的东西 |
| 重排过的权重 | 低比特线性层、MoE 专家 | `qkv_proj` 的 4 bit 权重约 12.6 MB | 进程的生命周期 | checkpoint 里是量化方法的布局，重排在加载后做 | 实现只能选一次，在重排之前 |
| KV cache | attention 后端 | Llama 3 8B 一个块在一层里占 256 KiB，随并发请求数和上下文长度涨 | 到请求结束，不跨进程 | 不进，丢了从头重算 | 布局启动时定；每步变的只是传入的索引；CUDA Graph 下原地改写 |
| 候选的缓冲区 | all-reduce | custom all-reduce 的数据缓冲区 16 MiB，PyTorch 对称内存 32 MiB（H100、TP = 4，每个 rank） | 进程的生命周期 | 不进 | 所有候选常驻，启动时探测 |
| 每请求的 seed | 采样 | 一个 64 位整数 | 到请求结束 | 不进 | 噪声由（seed，位置，token 编号）算出，不存发生器 |
| 为反向保存的张量 | 带反向的算子 | SwiGLU 原语写法每层 672 MiB，32 层 21 GiB | 从前向到本步反向 | 不进 | 不能原地改写；决定存哪些、什么格式、放在哪；可重放 |
| 优化器的 $$m$$、$$v$$、步数 | 优化器 | 参数的两倍，Llama 3 8B 是 64.2 GB | 整个训练任务，跨进程重启 | `optimizer.state_dict()` | 访存量与 checkpoint 体积；丢了不报错 |
| FP8 的 scale 与 amax 历史 | Transformer Engine 的线性层 | 每个模块约 20 KiB（L = 1024） | 整个训练任务，跨进程重启 | `get_extra_state()` | 重计算、多卡归约、CUDA Graph 三条约束；丢了不报错 |

Table: 各篇里出现的状态，按存活时间由短到长排（Llama 3 8B，8192 个 token）

**说明**：

- 推理侧的状态要么加载时定死（权重布局），要么是可以重算出来的缓存（KV cache）；训练侧的优化器状态和 FP8 状态是算不回来的历史，所以要进 checkpoint，验收必须有「存、读、再走一步」的对照；
- 状态越小不等于约束越少：64.2 GB 的优化器状态只牵扯访存和 checkpoint 体积，几 KiB 的 FP8 状态由前向里的算子顺带更新，于是被重计算、多卡、图捕获逐一牵扯。

### 6. 概念表

| 概念 | 一句话 | 详见 |
|---|---|---|
| 五条实现路线 | 原语组合、编译器生成、图上按模式替换、直接手写、调外部库；是「kernel 从哪来」和「怎样和前后的算子融合」两个维度 | [《算子的实现路线》](/operator-implementation-routes.html) |
| Python 入口 | 手写的 kernel 让 Python 调到的三种办法：注册成 PyTorch 算子、直接调 Triton 这类 Python 函数、import 外部库的包 | [《算子的实现路线》](/operator-implementation-routes.html) |
| 融合、不透明 | 相邻几步放进一个 kernel，中间结果不写回显存；编译器只知道形状、看不到里面算什么 | [《算子的实现路线》](/operator-implementation-routes.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 契约 | 公式加容忍度：与基准的差不超过 atol + rtol × 基准值 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html) |
| 参考实现 | 只用 PyTorch 原语写的那一份：语义、对拍基准、兜底 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html)、[《算子的实现路线》](/operator-implementation-routes.html) |
| schema、DispatchKey、Fake 实现 | 参数和哪些会被改写；按设备挂实现的键；编译时只推形状的实现 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html) |
| `CustomOp` | vLLM 放在模型层和 PyTorch 算子之间、按平台分方法的一层，构造时选一个方法 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html) |
| 权重布局、重排 | 权重在显存里怎么排是实现的一部分；`process_weights_after_loading` 把 checkpoint 排成 kernel 要的布局 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| 候选表 | 按格式分、按平台列、按性能排的 kernel 类列表，从前往后取第一个能用的 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| attention 后端 | 声明、每步的元数据、写与读三个类，和 KV cache 的布局一起交 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| `block_table`、`slot_mapping` | 请求的第几块是哪个物理块；本步每个 token 写到哪个 slot | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| MoE 的四段与激活格式 | 路由、prepare、专家计算、finalize；专家段与 prepare/finalize 靠激活格式对上 | [《MoE 层》](/moe-layer-operators.html) |
| oracle、调优配置 | 构造时按量化格式选专家实现；每步按 token 数查分块参数 | [《MoE 层》](/moe-layer-operators.html) |
| `should_*` | 候选自己回答「这个输入我接不接」，只读元信息 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 融合采样、分步采样 | 一个 kernel 做完过滤和抽样；过滤加 Gumbel kernel，噪声可按请求复现 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 保存的张量 | autograd 节点对前向那块内存的引用加版本号，占到反向 | [《带反向的算子》](/operators-with-backward.html) |
| 重计算、可重放 | 前向不存、反向时把这一段重跑；要求两遍给出同样的结果 | [《带反向的算子》](/operators-with-backward.html) |
| 跨步状态 | 这一步算出来、下一步还要用的东西：优化器的矩、FP8 的 scale 与 amax 历史 | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html) |
| delayed scaling | 用历史的 amax 定这一步的 scale | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html) |
| 融合 pass | 编译时在图里找出一段固定组合，换成一个融合 kernel | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 捕获档位 | CUDA Graph 只录一组固定的 batch 大小，实际的 batch 向上补齐 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 互不兼容的持久布局 | 每个候选实现要求权重或 KV cache 按自己的方式排；候选之间共用一份布局时仍能在运行中切换 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 执行方式改写「每步定」 | 回放 CUDA Graph 时图内的选择每个捕获尺寸定一次，开编译时融合 pass 按 token 数范围在编译时定 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 选择层的四个条件 | 有序候选、能力自声明、必定成功的兜底、可解释可观测 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 越层写法 | 选择写进了共用的模型代码、kernel 的 launch 函数或环境变量 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |

Table: 系列概念与对应文章

## 四、常见误区

| 误区 | 事实 | 详见 |
|---|---|---|
| 手写 kernel 总比编译器生成的快 | 只在单独跑时成立；不透明的调用会挡住跨算子融合 | [《算子的实现路线》](/operator-implementation-routes.html) |
| 五条路线要选一条 | 不互斥：同一张图里各段可以走不同的路线 | [《算子的实现路线》](/operator-implementation-routes.html) |
| Python 要调一个 kernel，先得把它注册成 PyTorch 算子 | Triton 写的 kernel 直接启动；只有 C++ / CUDA 写的，或要带着 schema 进编译图的才需要注册 | [《算子的实现路线》](/operator-implementation-routes.html) |
| 写算子就是写 kernel | kernel 只是六样里「实现」的一步，之前要定契约，之后要测试、打包 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html) |
| 两个实现的输出不逐位相同，就有一个错了 | 两种舍入顺序差一格，都符合公式；对不对看容忍度 | [《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html) |
| 同一种量化格式的 kernel 可以运行时互换 | 每个 kernel 的权重布局不同，重排之后别的 kernel 读不了；能切换的只有读同一份权重的两个 kernel | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| 量化 kernel 的测试和未量化的 `F.linear` 比 | 和「激活 × 解量化后的权重」比，量化误差不算 kernel 的错 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| 同样 8 bit，FP8 总比 int8 准 | 看激活的分布：没有异常值时 int8 误差 0.0117、FP8 0.0383；有异常值时 int8 0.0502、FP8 0.0258 | [《低比特线性层》](/low-bit-linear-layer-operators.html) |
| 换 attention 后端只是换一个函数 | 布局、写入、元数据、CUDA Graph 支持程度一起换 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| KV cache 每层各分配一块 | v0.35.0 里是全模型一块缓冲区，各层取视图 | [《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html) |
| MoE 层是一个 kernel | 四段，每段有多种实现，靠激活格式等三样东西对上 | [《MoE 层》](/moe-layer-operators.html) |
| 没有调优文件 MoE 会报错 | 用默认配置，打一条警告 | [《MoE 层》](/moe-layer-operators.html) |
| all-reduce 启动时选定一个实现 | 候选全部常驻，每次调用按消息大小选 | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 同一个请求的输出不该随拼批对象变 | all-reduce 的实现和采样的路径都可能随 batch 的组成变；要固定，用批不变开关和每请求的 seed | [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html) |
| 推理算子加一个 `backward` 就能训练 | 还要决定保存什么、能不能重放，原地写输出的 schema 也要改成函数式 | [《带反向的算子》](/operators-with-backward.html) |
| 重计算只是用时间换显存，对算子没有要求 | 段内的随机数和有状态算子两遍不一致时梯度是错的，而且不报错 | [《带反向的算子》](/operators-with-backward.html) |
| foreach 减少了读写量 | 只减少了算子调用次数，每个参数仍读写 80 字节 | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html) |
| 状态可以都登记成 buffer | 第一次前向才创建、形状取决于配方的状态登记不了，要走 `get_extra_state` | [《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html) |
| 开不开编译跑的是同一个 kernel | H100 上默认一个是手写 CUDA kernel，一个是 Inductor 生成的 Triton kernel | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 默认日志里能看到每层选了哪个 kernel | 线性层、attention、MoE 选中了谁都在 debug 级 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 这么多套选择机制是历史包袱，应该合成一套 | 绑的东西不同，能定的时间点就不同；满足三个条件的 vLLM IR 也被弃用了 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 权重按 kernel 重排过的算子，运行中都换不了实现 | 看候选之间是否共用一份布局：`RDNAHybridW4A16LinearKernel`、`TritonOrDeepGemmExperts` 内部的两个实现读同一份权重，能切换 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 回退都应该打告警 | 每次调用随形状发生的回退属于正常工况，告警会淹没日志 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |

Table: 常见误区与事实

## 五、通关自测

### A. 判断与计算（10 题）

1. 计算：一个新实现在 bf16 上对某个元素算出 1.8671875，参考实现的输出是 1.859375。它能通过比对吗？这个位置最多允许差几格（1 到 2 之间 bf16 相邻两个数相差 0.0078125）？

   <details markdown="1"><summary>答案</summary>

   能。差值 0.0078125，是 1 格；容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$。$$0.03075 \div 0.0078125 \approx 3.9$$，最多允许 3 格。

   </details>

2. 计算：Llama 3 8B 的 `qkv_proj`（输入维 4096、输出维 6144）未量化时占多少？对称 4 bit 量化后 `qweight` 占多少字节？它在 GPTQ checkpoint 和 Marlin 布局下各是什么形状？

   <details markdown="1"><summary>答案</summary>

   未量化是 4096 × 6144 个 bf16，约 50.3 MB。4 bit 后 $$4096 \times 6144 \div 2 = 12{,}582{,}912$$ 字节，约 12.6 MB。GPTQ checkpoint 是 `(512, 6144)` 的 int32，沿输入维每 8 个打包；Marlin 是 `(256, 12288)`。两者字节数相同，顺序不同。

   </details>

3. 计算：块大小 4，一个请求的 `block_table` 行是 [5, 2, 7]，已有 9 个 token。下一步 decode 的新 token 写到哪个 slot？这个请求什么时候需要调度器分配新块？

   <details markdown="1"><summary>答案</summary>

   新 token 的位置是 9：9 // 4 = 2，第 2 列是块 7，块内偏移 1，slot = 7 × 4 + 1 = 29。位置 10、11 写到 slot 30、31；位置 12 要第 3 列，块表里还没有，那一步之前调度器要先分配一个新块。

   </details>

4. 计算：3 个 token、3 个专家、top-2，三个专家分到 2、1、3 行，块大小取 2。补齐后的索引数组多长？补位填什么值？

   <details markdown="1"><summary>答案</summary>

   各补齐到 2 的倍数是 2、2、4，共 8。补位填 M × top_k = 3 × 2 = 6，它不是任何合法的展平下标。

   </details>

5. 计算：Llama 3 8B、bf16、TP = 4，单机 H100、默认开关、不开编译。一步 64 个请求的 decode 和一步 8192 个 token 的 prefill，一次 all-reduce 的消息各多大，各走哪个实现？

   <details markdown="1"><summary>答案</summary>

   decode：64 × 4096 × 2 = 512 KiB，不超过 FlashInfer 在 4 卡上的 2 MiB 上限，走 FlashInfer。prefill：8192 × 4096 × 2 = 64 MiB，FlashInfer（上限 2 MiB）、vLLM custom（小于 8 MiB）、PyTorch 对称内存（不超过 32 MiB）都不接，走 pynccl。

   </details>

6. 判断：H100 上用 vLLM 的默认配置服务 Llama 3 8B，`input_layernorm` 每步启动的是 `csrc/layernorm_kernels.cu` 里的 `rms_norm_kernel`。

   <details markdown="1"><summary>答案</summary>

   错。默认开编译，`custom_ops` 默认 `none`，优先级表默认 `["native"]`：`VllmIRLoweringPass` 把 IR 节点换成一串原语，由 Inductor 融合生成 Triton kernel，profiler 里看到的是 `triton_` 开头的 kernel。加 `--enforce-eager` 后优先级表是 `["vllm_c", "native"]`，才是 `rms_norm_kernel`。

   </details>

7. 计算：Llama 3 8B、8192 个 token、bf16。SwiGLU 一段用原语写法每层为反向保存多少？换成 `SwiGLUFunction` 再打开 `fp8_input_store` 呢？32 层一共省多少？

   <details markdown="1"><summary>答案</summary>

   一个 [8192, 14336] 的 bf16 张量是 224 MiB。原语写法存三个，672 MiB。`SwiGLUFunction` 只存 [8192, 28672] 的输入，FP8 下每个元素 1 字节，224 MiB。每层省 448 MiB，32 层省 14 GiB。

   </details>

8. 判断并说明：构造 `torch.optim.AdamW(model.parameters(), lr=3e-4)`，模型在 CUDA 上，用的是 fused 实现，每个参数读写 28 字节。

   <details markdown="1"><summary>答案</summary>

   错。`fused`、`foreach` 都不指定时，CUDA 上用 foreach：每个（设备，类型）组 9 次算子调用，每个参数仍读写 80 字节，另有一份和全部参数一样大的临时张量。要 28 字节得显式传 `fused=True`。

   </details>

9. 计算：给 W4A16 的候选表加一个「解量化成 bf16 再做矩阵乘」的兜底。按 H100 的 3.35 TB/s 估算，Llama 3 8B 全部线性层在一个 decode 步里的权重访存下限从多少变成多少？

   <details markdown="1"><summary>答案</summary>

   原生 W4A16 读 4 bit 权重约 3.49 GB，加上 group size 128 的 bf16 scale 约 0.11 GB，共约 3.60 GB，下限约 1.07 ms。兜底还要写一遍 bf16 权重约 13.96 GB、矩阵乘再读一遍约 13.96 GB，共约 31.5 GB，下限约 9.4 ms，约为原生 kernel 的 8.8 倍。

   </details>

10. 判断：H100、TP = 4、Llama 3 8B，默认配置（开编译，`FULL_AND_PIECEWISE`，装了 FlashInfer）。一步 64 个请求的纯 decode 和一步 8192 个 token 的 prefill，「all-reduce 用哪个实现」各在什么时候定下？采样走融合还是分步，又在什么时候判断？

    <details markdown="1"><summary>答案</summary>

    decode：64 个 token 落在 `max_token_num`（2 MiB ÷ (4096 × 2) = 256）以内的编译范围里，编译这一段时 `AllReduceFusionPass` 已经把「all-reduce + RMSNorm」换成 FlashInfer 的融合 kernel，不再经过判断链；64 又是一个捕获档位，纯 decode 回放完整的图，录在图里的就是这个融合 kernel。prefill：8192 个 token 超过 256，图里保留 all-reduce 节点；也超过捕获上限 512，不回放图，每次调用都走判断链，64 MiB 的消息落到 pynccl。采样在模型的 `forward` 之外，不进图，两种 batch 都是每步判断。

    </details>

### B. 跨篇综合（5 题）

1. 同一套部署（Llama 3 8B 的 GPTQ 4 bit 版本，默认配置）从 H100 换到 compute capability 10.0 的 B200：`qkv_proj` 的 kernel、attention 后端、RMSNorm 的实现、CUDA Graph 的捕获档位，各会怎样？哪些变化需要重新加载或重新捕获？

   <details markdown="1"><summary>答案</summary>

   [《低比特线性层》](/low-bit-linear-layer-operators.html)：H100 选 `MacheteLinearKernel`，它和 `CutlassW4A8LinearKernel` 都要求算力正好是 90，B200 上落到 `MarlinLinearKernel`；权重按 Marlin 的布局重排，这发生在加载时。[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)：优先级表按 compute capability 给，H100 默认 `FLASH_ATTN`，B200 默认 `FLASHINFER`，KV cache 按新后端的要求分配，元数据和 CUDA Graph 的支持级别跟着变。[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#2-开编译参考实现能被融合)：RMSNorm 什么都不绑，默认开编译时两块卡上都是参考实现的原语交给 Inductor。[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-full_and_piecewise默认的捕获方式)：数据中心 Blackwell 上平台给了另一组默认的捕获档位。这些都是启动时一次性的决定，换卡等于重新启动，权重重排、KV cache 分配、编译和捕获全部重做。

   </details>

2. 给一块树外的新硬件做适配，目标是把一个 W4A16 的 Llama 跑起来。RMSNorm 与激活、量化线性层、attention、all-reduce 各自最少要做什么？哪些可以先不做、用回退？

   <details markdown="1"><summary>答案</summary>

   RMSNorm 与激活：可以什么都不做。`CustomOp` 的 `forward_oot` 在基类里转调 `forward_native`，原语能跑就能用（[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#10-rmsnorm-的几个方法各写了什么)）。量化线性层：必须做。候选表里没有这个平台的键，选择函数取到空表直接抛 `ValueError`；要用 `register_linear_kernel` 登记一个 kernel，实现四个方法（[《低比特线性层》](/low-bit-linear-layer-operators.html)）。attention：必须做。它没有兜底，平台的 `get_attn_backend_cls` 返回空串时抛 `ValueError`；要交一个后端的三个类，`_cudagraph_support` 可以先设 `NEVER`（[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)）。all-reduce：单卡不需要；多卡时树外平台换掉整个 communicator（[《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html)）。更大的替换用 `PluggableLayer.register_oot` 换整个层的类（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#13-不选-kernel-的两套机制pluggablelayer-与按硬件分开的模型目录)）。先做哪个的依据是有没有兜底：有原语兜底的可以后做，绑持久布局的两类没有兜底，必须先做。

   </details>

3. 用户报告：同一个请求、同样的参数，单独发和高峰期发得到的输出不同。按本系列的内容，差异可能出在哪几类算子上？各用什么开关固定？固定之后付出什么？

   <details markdown="1"><summary>答案</summary>

   [《每步动态选择的算子——all-reduce 与采样》](/per-step-selected-operators-all-reduce-and-sampling.html)给了两处：和不同的请求拼批，token 数不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同；和一个带 seed 或贪心的请求拼在一批，采样从融合换到分步，随机数来源不同，抽到的 token 可能不同（分布相同）。固定的办法：`VLLM_BATCH_INVARIANT=1` 把顺序不固定的 all-reduce 候选关掉，all-reduce + RMSNorm 的融合也随之关闭；给请求带上 `seed`，它所在的批都走由（seed，位置）决定噪声的 Gumbel kernel。同一个开关还会影响别的算子：RMSNorm 的 `forward_cuda` 在批不变模式下调专门的 kernel（[《无状态小算子——RMSNorm、激活与 RoPE》](/operator-from-requirement-to-delivery.html#10-rmsnorm-的几个方法各写了什么)），attention 的选择会筛掉没声明支持批不变的后端（[《attention 后端与 KV cache》](/attention-backends-and-kv-cache-operators.html)）。代价是放弃按消息大小选最快的实现和融合采样。排查时先按[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-各类算子怎样确认实际跑的是哪个实现)确认两次请求实际走的实现。

   </details>

4. 把《无状态小算子——RMSNorm、激活与 RoPE》里手写的 CUDA RMSNorm kernel 用到 Megatron-LM 的训练里，训练开了激活重计算和 FP8。要改哪些东西，验收做哪几项？

   <details markdown="1"><summary>答案</summary>

   [《带反向的算子》](/operators-with-backward.html)的例子 3：前向是外部 kernel，并且要让编译器认得它，用 `custom_op` 加 `register_autograd`。推理用的那个算子把结果写进调用者传入的输出，schema 里声明了修改参数，`register_autograd` 不接受，要先做一个函数式的、多返回每行 $$r$$ 的版本；`setup_context` 存 `x`、`weight` 和 $$r$$；反向再写一个融合 kernel。还要补一条 float64 的路径给 `gradcheck`。验收：手算的四个数核对、`gradcheck`、`opcheck`（样例输入要有需要梯度的）、反向 kernel 和原语版的数值比对。重计算方面，RMSNorm 没有随机数也没有跨步状态，本身可重放；但同一段里如果有 Transformer Engine 的 FP8 线性层，要用 Transformer Engine 自己的 `checkpoint` 包这一段，否则第二遍前向用的是更新后的 scale，梯度是错的而且不报错（[《训练特有的算子——融合优化器与有状态的 FP8》](/training-only-operators-fused-optimizers-and-stateful-fp8.html)）。

   </details>

5. 一个 FP8 静态量化的 Llama 部署在 H100 上，默认开编译。部署者为了「用上手写 kernel」，把 `rms_norm` 换成了 `vllm_c`。「加残差 + RMSNorm + 量化」这一段会发生什么？怎样确认？要做到一个 kernel 有哪两条路？

   <details markdown="1"><summary>答案</summary>

   [《无状态小算子——RMSNorm、激活与 RoPE》的第五章](/operator-from-requirement-to-delivery.html#五什么时候选哪种实现)：默认时三步全是原语，Inductor 融成一个 kernel，每元素 7 字节。换成 `vllm_c` 后，图里是一个不透明的外部调用，Inductor 对它前后都不融；没有融合 kernel 时是两个 kernel、11 字节。但优先级表首项不是 `native` 正是打开 RMSNorm 与量化融合 pass 的条件之一，`RMSNormQuantFusionPass` 会把「`fused_add_rms_norm` 后接静态 FP8 量化」换成手写的融合 kernel，回到一个 kernel；模式匹配不上时才停在两个 kernel。确认办法见[《算子的运行与排障》的「确认融合有没有生效」](/operator-runtime-and-troubleshooting.html#6-确认融合有没有生效)：info 日志里最终的优先级表，debug 日志里 `fusion pass matches` 的匹配数（命中编译缓存时没有），最后用 profiler 看这一段实际启动了几个 kernel、名字是不是 `triton_` 开头。优先级表进编译缓存键，改了它会重新编译。两条路：保持默认交给 Inductor（对任何后继操作都适用），或者手写融合 kernel 加融合 pass（每种组合都要人写）。另外 `--ir-op-priority` 已弃用，用了会打警告（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#4-vllm-ir-的优先级表什么都不绑可以推迟到编译时)）。

   </details>

### C. 面试题（8 题）

1. 你写了一个又对又快的 CUDA kernel，要让 vLLM 跑模型时真的调到它，还差什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 六样：契约（公式加容忍度，一份原语写的参考实现）、实现、选择、与编译器的接口（schema、Fake 实现）、测试（和参考实现比、`opcheck`）、交付（`.so`、wheel、stable ABI）。C++ / CUDA 写的 kernel 要注册成 PyTorch 算子，Python 里才调得到；Triton 写的可以直接启动，但要带着 schema 进编译图时也得登记。(2) 先问它绑了什么：什么都不绑的走 `CustomOp`；绑权重布局的要交重排函数和能力声明，进候选表；绑 KV cache 的要交整个后端；绑本步属性的要交 `should_*`。(3) 绑什么决定什么时候被选：构造时、加载时还是每次调用。(4) 开编译时一个不透明的 kernel 会挡住融合，要算整张图的账。(5) 最后确认线上真的选中了它。
   **追问方向**：没有 Fake 实现会怎样；容忍度怎么定；开编译时默认为什么不用你的 kernel；kernel 用 Triton 写时还要不要注册。
   **好答案与一般答案的区别**：一般答案说「注册成 PyTorch 算子，在模型里调」；好答案先按绑什么分类，再说每一类多交什么、错了在什么时候暴露。

   </details>

2. vLLM 里选一个实现有 `CustomOp`、候选表、attention 后端、MoE 的 oracle、all-reduce 的判断链好几套写法，为什么不合成一套？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 各类算子的实现绑的东西不同，能做决定的时间点就不同：绑持久布局的最晚在构造或加载时定，定了不能换；绑本步属性的最早到调用时才能定；什么都不绑的哪个时间点都行。(2) 同时绑两样的 MoE 拆成两次定；执行方式又会改写时间点：回放 CUDA Graph 时图内的每步选择变成每个捕获尺寸定一次。(3) 每套机制回答的是同样的五个问题，可以用四个条件评判，但没有一套四条全满足。(4) vLLM IR 是为「同一算子多个实现」专门设计的，满足前三条，仍被弃用：上游改成每家硬件一份模型代码、融合写进模型之后，这一层要选的东西少了。
   **追问方向**：哪些机制有兜底、为什么；部署者能覆盖到什么程度；如果让你重新设计，哪些可以统一。
   **好答案与一般答案的区别**：一般答案说「历史原因」；好答案用「绑什么 → 什么时候定」解释每一套为什么长成这样，并能指出各套在可观测性和覆盖方式上的具体缺口。

   </details>

3. 同一个算子有哪些实现方式？手写 kernel 是不是最快的？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 五条路线：原语组合、编译器生成、图上按模式替换、直接手写、调外部库，不互斥；它们是两个维度：kernel 从哪来，怎样和前后的算子融合（编译器自动融、pass 按模式替换、模型代码里直接调融合算子）。(2) 不开编译时手写 kernel 单点快：`rms_norm` 从 8 个 kernel、每元素 36 字节变成 1 个、4 字节。(3) 开编译时参考实现能被融合：三步一个 kernel、7 字节；手写的不透明调用把它拆成两个、11 字节。(4) 所以带宽受限的小算子交给编译器，贴着硬件代际的矩阵乘、attention、MoE 专家计算调库或手写。(5) 手写打断融合时补融合 kernel：用 pass 换进图，或写进模型代码。
   **追问方向**：不透明算子的四项代价；融合写进模型代码的代价；一个团队该维护几种技术栈。
   **好答案与一般答案的区别**：一般答案比较单个 kernel 的速度；好答案用读写字节数把「快不快」放到整张图上算，并说得出默认值为什么随开不开编译变。

   </details>

4. 低比特线性层为什么不能在运行时按 batch 大小切换 kernel？如果一定要切，有什么办法？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 布局、重排函数、kernel 是一套；选中之后权重被重排成这个 kernel 的布局，别的 kernel 读不了。(2) 要切换就得重新加载并重排，或者存两份权重（Llama 3 8B 的 4 bit 线性层权重一份约 3.5 GB）。(3) 例外是一个候选内部的两个 kernel 读同一份权重：ROCm 上的 `RDNAHybridW4A16LinearKernel` 按激活行数在 HIP 的 skinny GEMM 和 Triton kernel 之间切换，MoE 的 `TritonOrDeepGemmExperts` 每步在 DeepGEMM 和 Triton 之间切换；决定能不能切的是候选之间是否共用同一份持久布局。(4) 所以要每步切换，前提是设计一种两个 kernel 都能读的布局。
   **追问方向**：新 kernel 排在候选表的哪里；表尾放了兜底之后追加的候选怎么办；怎样测重排。
   **好答案与一般答案的区别**：一般答案说「切换有开销」；好答案指出约束来自被改写的数据，并能举出能切换的例子说明条件。

   </details>

5. 给一块新硬件写一个 attention 后端，要交哪些东西？CUDA Graph 怎么处理？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三个类：`AttentionBackend`（能力声明、对 KV cache 的布局和块大小提要求）、`AttentionMetadataBuilder`（每步一次 `build`）、`AttentionImpl`（每层每步一次写、一次读）。(2) 先定 KV 的排法，能沿用「K、V 拼在最后一维」就沿用现成的写入函数。(3) 正确性和连续历史上的参考实现比，先过纯 decode，再过 prefill 和混合 batch，块号要打乱。(4) CUDA Graph：`_cudagraph_support` 先设 `NEVER`，再把 `forward` 里的分配和随数据变的分支挪进 `build`，逐级提高；每步变化的张量原地改写，补齐的行不能影响结果。(5) 登记进枚举和平台的优先级表；选不到没有兜底。
   **追问方向**：`plan` 这类要看本步数据的工作放在哪；全模型的支持级别怎么定；什么时候该新写一个后端而不是在旧后端里加分支。
   **好答案与一般答案的区别**：一般答案只讲 attention kernel；好答案把 KV cache 的布局、写入、元数据和 kernel 当成一个整体来交，并给出从 `NEVER` 逐级提高的落地顺序。

   </details>

6. 把一个推理算子改成能训练的，要多做什么？训练时显存不够，从算子的角度有哪些办法？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 多三样：反向、为反向保存的张量、可重放。(2) 写反向五种方式，按前向能不能用原语拼、保存量和 kernel 数是否成问题、编译器能不能解决、要不要 schema 来选。(3) 保存量要乘层数：SwiGLU 一段原语写法每层 672 MiB，32 层 21 GiB，峰值在前向结束时。(4) 省法：只存输入（448 MiB）、存低精度（224 MiB，动了反向的数值）、卸载到 CPU、整段重计算。(5) 重计算要求段内可重放；随机数和 FP8 的 scale 是两个要专门处理的状态。(6) 验收加 `gradcheck`，随机算子加开、关重计算比梯度。
   **追问方向**：`gradcheck` 过了还可能错在哪；原地写输出的推理 schema 为什么不能直接用；优化器的显存怎么省。
   **好答案与一般答案的区别**：一般答案停在「写一个 `backward`」；好答案算得出保存量，并知道哪些错误程序不会报。

   </details>

7. 首选的实现用不了时，应该静默回退还是报错？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 看失败的粒度和时间点。(2) 每次调用随形状或参数发生的回退属于正常工况，静默，但留计数或 debug 日志。(3) 启动时一次性决定的：有兜底就回退并打 warning、列出每个候选的理由；没有兜底就报错并附全部理由。(4) 部署者显式指定的实现不可用时报错。(5) 兜底的代价：性能（W4A16 解量化兜底约 8.8 倍）、显存与速度二选一、掩盖首选实现的失效。
   **追问方向**：为什么绑持久布局的三套都没有兜底；回退了怎么让人知道比例；显式指定时退回自动选择有什么问题。
   **好答案与一般答案的区别**：一般答案选一边；好答案给出判断树，并能用具体的倍数说明为什么有的地方报错比回退好。

   </details>

8. 线上一个算子结果不对或者变慢了，你按什么顺序查？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先分启动失败和运行异常。(2) 运行异常先确认实际跑的是哪个实现：带 debug 日志重启一次；构造时选的读层对象；每步才选的对照判断条件；最后用 profiler 看实际启动的 kernel。(3) 固定输入和优先级，一次只改一个开关：先单关 CUDA Graph，再切 eager。(4) 四类症状各修在一层：起不来修交付或签名；选错或回退修配置或能力声明；数值超出容忍度修 kernel；变慢先看是不是回退、融合没发生或缓存键变了。
   **追问方向**：为什么不能从没有跳过日志推断选中了谁；同一个请求随拼批对象变是不是 bug；开不开编译结果不同怎么归因。
   **好答案与一般答案的区别**：一般答案直接怀疑 kernel；好答案先确认选中了谁，并知道每类算子的选择结果各在哪里看。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出各篇各讲什么；知道契约、参考实现、`CustomOp`、候选表、attention 后端、oracle、`should_*`、保存的张量、跨步状态这些名词 |
| 掌握 | A 组能不翻书答对 8 题以上<br/>B 组能解释每题里每类算子的结论来自它绑了什么<br/>下面的动手任务至少完成两个，其中一个是训练侧的 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释各篇里反直觉的结论（开编译时默认不用手写 kernel、低比特线性层没有兜底、带 seed 的请求让整批换采样路径、`gradcheck` 过了梯度仍可能错、满足三个条件的选择层被弃用）为什么成立<br/>拿到一类没讲过的算子，能先说出它绑了什么、最晚什么时候定、要多交什么 |

Table: 掌握程度的判据

动手任务对应总纲「最终目标」里的五项。前四项先在 CPU 上用 PyTorch 做出最小版本，有对应硬件时再接进真实的引擎：

| 任务 | 要交出的东西 | 看哪几节 | 验收 |
|---|---|---|---|
| 给 vLLM 加一种低比特线性层 kernel | 一种打包布局<br/>PyTorch 写的重排函数和参考前向<br/>实现四个方法的包装类<br/>候选表里的位置和理由 | [最小实现](/low-bit-linear-layer-operators.html#三用-pytorch-写一个最小实现)<br/>[现有实现的做法](/low-bit-linear-layer-operators.html#四现有实现的做法)<br/>[基类的方法](/low-bit-linear-layer-operators.html#2-基类的方法)<br/>[写一个新 kernel 的清单](/low-bit-linear-layer-operators.html#8-写一个新-kernel-的清单) | 重排和参考逐元素相等<br/>前向和「激活 × 解量化后的权重」在容忍度内一致<br/>选择测试选到它 |
| 写一个 attention 后端 | KV 的排法<br/>写入与读取<br/>builder<br/>三个类的声明与登记 | [最小实现](/attention-backends-and-kv-cache-operators.html#三自己实现一个带分页-kv-cache-的-attention)<br/>[一个后端的三个类](/attention-backends-and-kv-cache-operators.html#六接进-vllm一个后端的三个类)<br/>[CUDA Graph 对后端的约束](/attention-backends-and-kv-cache-operators.html#8-cuda-graph-对后端的约束)<br/>[测试与验收](/attention-backends-and-kv-cache-operators.html#七测试与验收) | 纯 decode、纯 prefill、混合 batch 都和连续历史上的参考实现一致<br/>块号打乱时仍一致<br/>声明的 CUDA Graph 级别和实际一致 |
| 加一种 MoE 专家实现 | 一个 `FusedMoEExpertsModular` 子类<br/>声明的激活格式<br/>权重转换<br/>oracle 里的登记 | [层的分段结构](/moe-layer-operators.html#四层的分段结构)<br/>[加一种专家实现](/moe-layer-operators.html#八接进-vllm加一种专家实现)<br/>[测试与验收](/moe-layer-operators.html#九测试与验收) | 和逐专家循环的参考实现在容忍度内一致<br/>能和至少一种 prepare/finalize 拼起来<br/>`--moe-backend` 指定时选中它 |
| 把一个推理算子改成能训练的 | 函数式的前向<br/>反向<br/>保存哪些张量、多少字节<br/>是否可重放的结论 | [什么时候选哪种](/operators-with-backward.html#6-什么时候选哪种)<br/>[RMSNorm 的三个版本](/operators-with-backward.html#五最小实现rmsnorm-的三个版本)<br/>[重计算](/operators-with-backward.html#七重计算被重算的一段要能重放)<br/>[跨步状态带来的约束](/training-only-operators-fused-optimizers-and-stateful-fp8.html#十跨步状态带来的约束) | `gradcheck` 通过<br/>`opcheck` 通过<br/>有随机数或状态时，开、关重计算梯度一致 |
| 在几种实现方式之间做选择并说出理由 | 一页说明：这个算子绑什么、最晚什么时候定、走五条路线里的哪条、选不到时怎么办 | [五条路线的对比与选择](/operator-implementation-routes.html#1-五条路线的对比与选择)<br/>[押注几种](/operator-implementation-routes.html#4-押注几种)<br/>[开不开编译时的账](/operator-from-requirement-to-delivery.html#五什么时候选哪种实现)<br/>[主表：选 kernel 或实现的十一行](/multiple-implementations-selection-and-fallback.html#2-主表选-kernel-或实现的十一行)<br/>[评判选择层的四个条件](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足的四个条件)<br/>[什么时候该静默、什么时候该报错](/multiple-implementations-selection-and-fallback.html#5-什么时候该静默什么时候该报错) | 每个结论有读写字节数、硬件条件或源码依据<br/>说得出换一个条件（开不开编译、换一代 GPU）结论怎样变 |

Table: 与系列目标对应的动手任务

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点，并完成两个动手任务。

## 六、下一步

本系列讨论的是 AI-Infra 引擎层里**单个算子**这一格：一类算子算什么、怎样实现、现有几种实现各怎么做、什么时候选哪种、怎样接进训练或推理引擎、接进去之后怎样确认和排障。以下方向与它紧邻，但不在范围内：

- **几百个算子作为一个整体怎么管**：算子分几层、放在哪个库、归谁，怎样保持数值一致和性能不退，怎样构建交付、准入和删除，怎样在库之间流动、兼容多家硬件，在《算子工程：从一个 kernel 到算子库生态》。它以本系列为前置；本系列只评判现有的各套选择机制，重新设计一个选择层该统一什么、该分开什么，是它的最后一篇《一个理想的算子选择层——该统一什么、该分开什么》。
- **kernel 的内层循环怎么写**：CUDA 执行模型、访存与规约、GEMM 与 Tensor Core、FlashAttention 的块内计算、量化 kernel 的解包与乘加，在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。本系列只讲每个 kernel 要求什么布局、接什么输入，不重讲内层循环。
- **量化算法本身**：GPTQ、AWQ 怎样求出量化后的整数，各种格式的精度取舍，在[《高效推理与压缩（算法侧）：解码、投机、量化与 KV》](/efficient-inference-and-compression-for-llms.html)。本系列从「checkpoint 里已经是量化好的权重」开始，只讲权重格式、布局和 kernel。
- **调度与 KV cache 的管理**：一步跑哪些请求、块怎样分配和回收、前缀缓存、采样参数与结构化输出，在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。本系列只看调度交给算子的东西：`block_table`、`slot_mapping`、本步的 token 数和采样参数。
- **训练系统**：并行策略、显存账、重计算的策略选择、checkpoint 的格式与容错，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。本系列只讲这些机制对单个算子的要求：保存什么、能不能重放、状态怎样进 `state_dict`。
- **集合通信的内部**：NCCL 的算法与通道、α-β 代价模型、RDMA，在[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。本系列只讲 all-reduce 的几种实现各接多大的消息、怎样按消息大小选。
- **算子系统本身的机制**：Dispatcher、`torch.library`、autograd 引擎、`torch.compile` 的各个阶段，在[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。本系列把它们当作已知，只讲一个算子在它们之上要登记什么。
- **ML 编译器的内部**：Triton 编译器怎样把块级程序变成机器码，在[《ML 编译器内部：从 SSA、MLIR 到 Triton 编译器》](/ml-compiler-internals.html)。本系列只把「编译器生成」当作五条路线之一，看它能融合什么、被什么打断。
- **整图级的部署**：把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器。本系列讲的都是算子级的实现，只在[《算子的实现路线》](/operator-implementation-routes.html)划了一次边界；这个方向目前没有对应的系列。
- 本系列在整张地图上的位置（L4 引擎层）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)。

[^q0]: 总纲分章导读里每篇的核心问题：同一份契约的五种做法、手写的 kernel 怎样让 Python 调到；vLLM 的 `RMSNorm` 层在各平台走到哪个方法、开不开编译时默认值为什么不同；低比特线性层为什么加载时就要定下 kernel、要实现哪四个方法；为什么换 attention 实现要整个后端一起换、一个后端交哪三个类；MoE 层的决定怎样拆成两次、加一种专家实现写什么；all-reduce 和采样为什么每步才能定、代价是什么；推理算子变成训练算子多交哪三样、反向的五种写法；优化器和 FP8 的状态存在哪里、怎样进 checkpoint；一次调用经过哪几站、出问题按什么顺序查；一次选择里的五个问题和评判选择层的四个条件。详见[第二章](#二逐篇回顾)。
[^q1]: 三步逐步物化每元素 87 字节、融成一个 kernel 7 字节、两个手写 kernel 11 字节，Python 入口三种；bf16 的容忍度 atol = 1e-3、rtol = 1.6e-2，两种舍入顺序 1.859375 对 1.8671875，不开编译时 `native` 8 个 kernel 对 `vllm_c` 1 个，默认名单不开编译 `["vllm_c", "native"]`、开编译 `["native"]`；`qkv_proj` 约 50.3 MB 对 12.6 MB，九张候选表 110 个条目，H100 选 Machete、A100 和 B200 选 Marlin，激活有异常值时 FP8 比 int8 准；slot = 块号 × 块大小 + 块内偏移，一个块在一层里 256 KiB，六种物理布局，H100 默认 `FLASH_ATTN`、B200 默认 `FLASHINFER`；MoE 的 17 个 prepare/finalize 类、14 项检查、369 个调优 JSON；每步 65 次 all-reduce、消息 8 KiB 到 64 MiB，融合采样四个排除条件；SwiGLU 每层 672、448、224 MiB；优化器状态 64.2 GB，每个参数读写 80 字节对 28 字节，默认不是 fused；RMSNorm 一次调用六站、18 个融合 pass 类、51 个捕获档位；主表十一行、四个条件、解量化兜底约 8.8 倍。详见[第一章](#一总览系列回答的问题与主线)和[第三章](#三贯穿全系列的几条线)。
[^q2]: 判断与计算、跨篇综合和面试题只能验收能否说清；动手任务还要交出能和参考实现对上的代码。A 组答对 8 题以上、B 组至少 4 题、C 组每题能说出一半以上要点，并完成两个动手任务（其中一个是训练侧的），才算掌握。再往上一级的标志是：拿到一类没讲过的算子，能先说出它绑了什么、最晚什么时候定、要多交什么。详见[通关自测](#五通关自测)。
