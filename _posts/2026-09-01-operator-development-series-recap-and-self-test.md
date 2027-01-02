---
layout: post
series: operator-development
title: "算子开发（19）：系列总结与通关自测"
subtitle: "Operator Development: Series Recap and Self-Test"
date: 2026-09-01 20:00:00
tags: [Operator, Kernel, PyTorch, vLLM, Quantization, Attention, MoE, AI, AI-Infra]
catalog: true
updated: 2026-12-31
---

> **更新 @2026-12-31**：本系列的源码引用基于 vLLM v0.35.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0 和 torchtitan v0.5.0。vLLM IR 在 v0.35.0 里仍在使用，但上游已标为弃用，本系列只讲它的思想。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

本系列的正文回答了[总纲](/operator-development-from-kernel-to-engine.html)提出的一个问题：**手里有一个算得又对又快的 kernel，离「模型跑起来时真的调到它」还差哪些东西**。第一部分先讲实现路线，再讲什么都不绑的一类算子，并用其中最简单的一个走完接进 PyTorch 和 vLLM 的每一步（[《算子的实现路线》](/operator-implementation-routes.html)、[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)、[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)）；之后按算子绑的东西由少到多排开：第二部分是绑权重布局或请求的线性层（[《低比特线性层》](/low-bit-linear-layer-operators.html)、[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html)），第三部分是绑跨步状态的序列算子（[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)、[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html)、[《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html)、[《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html)），第四部分是几样都绑的 MoE 层（[《MoE 层（上）——算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)、[《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html)），第五部分是每步才定的算子（[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)、[《采样算子——每步按请求选实现》](/sampling-operators.html)），第六部分是训练侧（[《带反向的算子》](/operators-with-backward.html)、[《融合优化器》](/fused-optimizer-operators.html)、[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html)）；第七部分把各类算子的选择放在一起比，再讲跑起来以后怎样确认和排障（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)）。源码基线是 vLLM v0.35.0、PyTorch v2.14.0、Megatron-LM core_v0.21.0、Transformer Engine v2.22.0、torchtitan v0.5.0，例子默认是 Llama 3 8B 和 H100，线性注意力一篇用 Qwen3-Next。

各篇自测考核单篇的机制，这里把各篇连起来：先用题目练计算、归类和取舍，再用一份[动手任务清单](#d-掌握判据)验收「拿到一类算子的需求能不能下手」。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

## 一、总览：系列回答的问题与主线

本系列的一句话主张是：**一个算子除了 kernel 还要交契约、选择、与编译器的接口、测试和交付；它的实现绑了什么，决定了它要多交什么，也决定了「用哪个实现」最早和最晚能在什么时候定。**

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 结论 |
|---|---|---|---|
| [01 算子的实现路线](/operator-implementation-routes.html) | 同一份契约有哪几种做法，各在什么时候选？相邻的几步由谁合进一个 kernel？ | 三条路线：原语组合、直接手写、调外部库<br/>三种融合办法：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子<br/>先问在不在热路径上，再看耗时由搬字节还是由运算量决定 | 三步逐步物化 16 次 ATen 调用、每元素 87 字节<br/>融成一个 kernel 7 字节，两个手写 kernel 11 字节<br/>编译器自动融合不用交东西；按模式替换交 kernel 加模式；直接调交 kernel 加表里一行，不开编译也生效 |
| [02 无状态小算子——RMSNorm、激活与 RoPE](/stateless-operators-rmsnorm-activation-and-rope.html) | 什么都不绑的小算子怎么实现？什么样算对？开不开编译时为什么选得不同？ | 耗时由搬字节决定，一行交给一个线程块<br/>不开编译时手写 kernel 单点快；开编译时参考实现能被融合 | 两种舍入顺序得到 1.859375 和 1.8671875，差一格，都对<br/>bf16 容忍度 atol = 1e-3、rtol = 1.6e-2<br/>不开编译：`native` 8 个 kernel、36 字节，`vllm_c` 1 个、4 字节<br/>默认名单：不开编译 `["vllm_c", "native"]`，开编译 `["native"]` |
| [03 算子接入——把 kernel 接进 PyTorch 和 vLLM](/operator-integration-pytorch-and-vllm.html) | 写好的 kernel 怎样让 Python 调到、怎样被模型用上、怎样证明它对？ | 一个算子交六样：契约、实现、选择、与编译器的接口、测试、交付<br/>`CustomOp` 构造时按平台选一个方法存起来<br/>测试先断言选中的是谁，再比数值 | Python 入口三种：注册成 PyTorch 算子、直接调 Triton kernel、import 外部库的包<br/>只有 C++ / CUDA 写的或要带 schema 进编译图的，才注册<br/>`custom_ops` 打底：开编译 `none`，不开编译 `all`<br/>`vllm/` 下 46 个 `CustomOp` 类<br/>stable ABI 让 `.so` 不随 PyTorch 版本重编 |
| [04 低比特线性层](/low-bit-linear-layer-operators.html) | 为什么加载时就要定下 kernel？接进去要实现什么？部署时选哪种格式？ | 布局、重排函数、kernel 是一套<br/>选了 kernel 就定了布局，只能在重排之前选一次<br/>decode 小 batch 受访存限制，只压权重的 W4A16 最划算；prefill 大 batch 受算力限制，激活也要低精度 | `qkv_proj` 4096 × 6144：bf16 约 50.3 MB，4 bit 约 12.6 MB<br/>`qkv_proj`、M = 8 的访存下界：BF16 15.07 µs，W4A16 3.92 µs<br/>M = 4096 的算力下界：BF16 与 W4A16 208.45 µs，FP8 104.17 µs<br/>FP8 的 W8A8 从 compute capability 89（Ada）起，FP4 的 W4A4 从 100（Blackwell）起<br/>H100 上 M 小于 164 时 W4A16 最快，以上 FP8 最快<br/>九张候选表、110 个条目；H100 选 Machete，A100、B200 选 Marlin<br/>四个方法：`is_supported`、`can_implement`、`process_weights_after_loading`、`apply_weights`<br/>mixed precision、int8、FP8 的表没有兜底，抛 `ValueError`<br/>最小 Triton kernel 边读边解包：`qkv_proj` 一步搬 13.0 MB，先解包再乘是 113.6 MB |
| [05 LoRA：按请求挂不同 adapter 的线性层](/lora-operators.html) | 同一批里各行乘不同的 adapter 时，权重怎样放、每步怎样取、一次启动怎样算完？ | 绑每个请求的 adapter：槽位启动时分配，「行 → 槽位」编号表每步重建<br/>基座照常走选中的 kernel，LoRA 一侧只读原始激活和槽位里的 A、B<br/>一个平台一个 `PunicaWrapper`，没有候选表 | Llama 3 8B、rank 16：LoRA 的计算量是基座的 0.60%<br/>四种算法的矩阵乘次数：请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次批量矩阵乘<br/>Triton 的 shrink、expand 每层每步 2 次启动，无论几个 adapter<br/>rank 16 时每个槽位 32 层共 80 MiB，和实际加载几个 adapter 无关<br/>23 个 `*WithLoRA` 类<br/>CUDA Graph 默认按 0 和 `max_loras + 1` 两档捕获<br/>最小 Triton kernel：grid 按组开满，行数不够的 program 早退<br/>S-LoRA 与 KV cache 共用页池、按真实 rank 分页 |
| [06 attention 后端与 KV cache（上）——KV 怎样排、写、读](/attention-backends-layout-write-and-read.html) | 为什么要整个后端一起换？kernel 怎样直接读分页的历史？ | 显存怎么排、谁来写、每步去哪里读，都要和 kernel 对得上<br/>kernel 里按请求和列号查 `block_table`，逐页读 | slot = 块号 × 块大小 + 块内偏移，补齐写 −1<br/>全模型一块缓冲区，每层一个 `[B, H, N, C]` 视图，六种物理布局<br/>Llama 3 8B 一个块在一层里占 256 KiB<br/>FP8 KV cache 没有 `k_scale` 时取 1.0；NVFP4 KV cache 只有 `FLASHINFER` 支持<br/>prefix caching 按整块命中，最后一个 token 一定重算<br/>最小 Triton kernel：逐页读，online softmax |
| [07 attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM](/attention-backends-selection-and-integration.html) | 启动时怎样选中一个后端？一个后端交哪几样？ | 平台给优先级表，后端自己检查，全部问完取最靠前的合格者<br/>三个类：声明、每步的元数据、写与读 | 选择的输入是 19 个配置字段<br/>H100 默认 `FLASH_ATTN`，B200 默认 `FLASHINFER`<br/>选不到是 `ValueError`，没有兜底<br/>一步 1 次 `build`、32 次写、32 次读<br/>`_cudagraph_support` 四个级别，全模型取最低 |
| [08 线性注意力与 SSM（上）——递推式与 prefill、decode 两套 kernel](/linear-attention-and-ssm-prefill-and-decode-kernels.html) | 同一个递推式，prefill 和 decode 为什么各要一套 kernel？一块里的 token 怎么同时算？ | prefill 按块、decode 单步更新，两套 kernel 读写同一个槽位<br/>块内解一个下三角方程组，沿块只排队传状态<br/>层类型一对一定后端，kernel 在层的构造函数里按平台选，有 Triton 兜底 | GDN 块长 64，4096 个 token 串行 64 步<br/>拆出 u、w 后串行的只剩 $$U = u - wS$$<br/>块内衰减比先掩码再取指数，否则 inf × 0 = NaN<br/>`MambaAttentionBackendEnum` 4 个成员<br/>H100 上 GDN prefill 用 FlashInfer，纯 decode 用 FLA packed decode<br/>Mamba-1 衰减是矩阵、只能扫描，Mamba-2 是标量、块内能矩阵乘 |
| [09 线性注意力与 SSM（下）——状态的存放、回退与接入](/linear-attention-and-ssm-state-and-integration.html) | 和 attention 后端差在哪？状态每步被覆盖，怎样回到过去？ | 状态定长、每步原地改写，和 KV cache 共用一个块池<br/>回不去的状态，要么提前存快照，要么从检查点重放<br/>后端只有两个类，计算写在层里 | Qwen3-Next 一个 GDN 层一个请求约 1.05 MiB，36 层 37.7 MiB，与上下文长度无关<br/>attention 的 `block_size` 调到 576，GDN 页补齐 7.46%<br/>三种办法：块边界快照、每个草稿 token 一个槽位、ReplaySSM<br/>整图 CUDA Graph 只用于纯 decode 的 batch |
| [10 MoE 层（上）——算什么、怎样分段、现有实现](/moe-layer-operators-computation-and-implementations.html) | 一个 MoE 层怎样一次启动做完所有专家，拆成几段以后靠什么对上？ | 按专家排序，一个 kernel 做完所有专家的矩阵乘<br/>拆成路由、prepare、专家计算、finalize 四段再拼<br/>相邻两段靠接口、激活格式、`_supports_parallel_config` 对上 | 7 个 token、4 个专家、top-2：算 14 次 FFN，全算是 28 次<br/>排序版三个索引数组：`order`、`offsets`、`inv`<br/>17 个 prepare/finalize 类，`experts/` 下 44 个文件<br/>分段之后组合数从相乘变成相加<br/>现有专家实现差在三处：怎样交排序结果、要不要换权重摆法、谁做加权求和 |
| [11 MoE 层（下）——选择、调参与接入](/moe-layer-operators-selection-and-integration.html) | 同时绑几样东西的整层算子，「用哪个实现」怎样拆成几次决定？怎样加一种实现？ | 构造时选专家实现，每步按 token 数查分块参数<br/>同一种格式的结果随 GPU 和并行方式变<br/>加一种专家实现写九个方法，在 oracle 里登记四处 | `is_supported_config` 14 项检查<br/>H100 分块 FP8：只开张量并行选 `TritonExperts`，`ep_size` 大于 1 选 `FlashInferExperts`；B200 选 TRT-LLM<br/>H100 上的 NVFP4 MoE 按 W4A16 执行<br/>369 个调优 JSON，取最近的键<br/>E8M0 默认开着：`TritonOrDeepGemmExperts` 固定用 DeepGEMM，设成 0 才每步按形状选<br/>候选顺序的依据分三种：注释写了原因、只写偏好、能从接口推出<br/>共享专家三种执行顺序<br/>组合测试容忍度 3e-2 |
| [12 通信算子——all-reduce 及其与计算的重叠](/communication-operators-all-reduce-and-overlap.html) | 每次调用才能定的选择写在哪里、代价是什么？通信怎样和 GEMM 重叠？ | 候选启动时建好常驻，每次调用按固定顺序逐个问 `should_*`<br/>拆成 reduce-scatter 与 all-gather 后，GEMM 按同样的边界分块，算完一块传一块<br/>重叠的门槛是 token 数够多才融合 | 每步 65 次 all-reduce，消息 8 KiB 到 64 MiB<br/>`CudaCommunicator` 8 个候选加一个兜底<br/>H100 上融合 all-reduce + RMSNorm 的上限：4 张卡 256 个 token，8 张卡 64 个，2 张卡全部融合<br/>四项代价<br/>`GemmRsAr` 的 `should_run` 要至少 128 个 token，MiniMax-M3 再加 1024 的门槛<br/>`sp_all_gather_matmul` 要每卡至少 1024 个 token |
| [13 采样算子——每步按请求选实现](/sampling-operators.html) | 按这一批请求的参数每步选实现，logits 改写和投机解码各在哪一步？ | 融合采样还是分步采样，每步按整批定，判断只读元信息<br/>bitmask、logit bias、惩罚等改写在选择之前做完，不影响选择<br/>有草稿 token 时整批走拒绝采样，输出分布不变 | 融合采样四个排除条件<br/>Gumbel 噪声由（seed，位置，token 编号）散列得到<br/>`Sampler` 里的改写顺序：logit bias、惩罚、屏蔽词、自定义 processor、思考预算、温度、min-p<br/>接受概率 min(1, p/q)，被拒的位置从 (p − q)+ 归一化后重采样<br/>拒绝采样四个 Triton kernel，不用融合采样 |
| [14 带反向的算子](/operators-with-backward.html) | 推理算子变成训练算子要多交什么？反向有哪几种写法？怎样换进训练框架？ | 多三样：反向、从前向留到反向的张量、能被原样重放<br/>写反向五种方式<br/>换进模型时参数的名字、形状、初始化不动，只换 `forward` | RMSNorm 原语写法建六个节点，多存一份和输入一样大的中间结果<br/>SwiGLU 三种写法每层 672、448、224 MiB，32 层 21、14、7 GiB<br/>重计算三条要求，前两条违反时不报错<br/>四类检查：`gradcheck`（float64）、`opcheck`、比数值、开关重计算比梯度<br/>挂上 LoRA，一层 2048 个 token 多存 16 MiB<br/>Triton 反向的 `dw` 两步归约，逐位可复现 |
| [15 融合优化器](/fused-optimizer-operators.html) | AdamW 的几种实现差在哪，优化器状态存在哪里、怎样进 checkpoint？Muon 怎样写？ | 三种实现读写同一份状态，差在一步拆成几次算子调用<br/>状态经 `optimizer.state_dict()` 进 checkpoint，丢了不报错<br/>Muon 的瓶颈是矩阵乘，不是读写 | 优化器状态是参数的两倍，Llama 3 8B 是 64.2 GB<br/>for-loop 9N 次运算，foreach 9 次调用，fused 2 次<br/>每个参数读写 80 字节对 28 字节<br/>默认不是 fused<br/>torchtitan 默认 `fused=True`，Megatron-LM 退到 PyTorch 时走 foreach<br/>Muon：5 次迭代 × 3 次矩阵乘，只给隐藏层的矩阵用 |
| [16 低精度训练算子：FP8 与 NVFP4](/low-precision-training-operators.html) | 缩放系数有几种定法，跨步的状态带来哪些约束，反向怎样写，降到 4 位还要多做什么，什么时候选哪种 recipe？ | delayed scaling 用历史的 amax，带跨步状态；current、按块、MXFP8 的 scale 取自这一步，不带<br/>跨步状态带来重计算、多卡、CUDA Graph 三条约束<br/>反向只新量化梯度，再做两次矩阵乘<br/>NVFP4 多做三件事：权重分方块、梯度随机舍入、随机 Hadamard 变换<br/>按 SM、CUDA 版本和数据的量级分布选 recipe | `Linear` 前向 `scale` [3]、`amax_history` [L, 3]，反向 [2]、[L, 2]<br/>状态经 `get_extra_state` 进 checkpoint，加载要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`<br/>按块默认激活 1×128、权重 128×128；MXFP8 每 32 个一块，scale 是 E8M0；NVFP4 每 16 个一块，权重 16×16<br/>比最大的一行小 $$10^5$$ 倍的那一行，整个张量一个 scale 时 44% 的元素变成 0<br/>不传 recipe：SM 10.x 用 MXFP8，SM 12.0 及以上用 current，其余用 delayed<br/>同一个 scale 管的数差到 2.9 万倍以上，分块才有区别<br/>`CustomRecipe` 只换量化 kernel<br/>Megatron-LM 的 `--fp8-recipe` 默认 `delayed` |
| [17 多实现的选择与回退](/multiple-implementations-selection-and-fallback.html) | 各套选择机制为什么并存？评判一个选择层看什么？选不到时怎么办？ | 绑的东西决定最早、最晚什么时候能定；执行方式再改写「每步定」<br/>四个条件：有序候选、能力自声明、必定成功的兜底、可解释 | 一次选择里的五个问题<br/>选择机制按什么时候定分三类：启动时、编译时、每次调用；另有两套不选 kernel 的机制单列<br/>三个问题决定悄悄换、告警还是报错<br/>`RDNAHybridW4A16LinearKernel`、`TritonOrDeepGemmExperts`：候选内部共用一份权重，能在运行中切换<br/>没有一套机制四条全满足；启动时选的，结果都在默认日志的汇总表里，差在理由<br/>解量化兜底让 decode 的权重访存从约 1.07 ms 变成约 9.4 ms，约 8.8 倍<br/>`FusedMoEFactory` 56 个参数 |
| [18 算子的运行与排障](/operator-runtime-and-troubleshooting.html) | 一次调用实际落到哪个实现？出问题先查什么？ | 不开编译每次调用都选，开编译在编译时选一次<br/>排障先确认实际跑的是哪个实现 | 不开编译时 RMSNorm 一次调用经过六站，四个选择点<br/>`rms_norm`、`fused_add_rms_norm` 各有一张候选表<br/>CUDA 上 44 个模型架构默认不开编译<br/>13 个文件、18 个融合 pass 类<br/>不透明算子四项代价<br/>H100 默认 51 个捕获档位，超过 512 个 token 不用 CUDA Graph<br/>线性层、attention、MoE 选中了谁在默认日志的汇总表里，没选上的理由在 debug 日志里<br/>隔离实验按运行方式分两套<br/>权重是 fp32 时手写 kernel 不接，每步从 65 个 kernel 变成 712 个 |

Table: 各篇的核心问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、逐篇回顾](#二逐篇回顾) | 每篇的核心问题（照抄总纲的分章导读）、结论、必记、常见误解 |
| [三、贯穿全系列的几条线](#三贯穿全系列的几条线) | 绑什么与什么时候定、实现路线与融合办法、每类算子多交什么、测试方法、状态，以及概念表 |
| [四、常见误区](#四常见误区) | 常见误区与事实 |
| [五、通关自测](#五通关自测) | A 判断与计算 12 题、B 跨篇综合 5 题、C 面试题 9 题、D 掌握判据与动手任务清单 |
| [六、下一步](#六下一步) | 相邻但没讲的主题，以及本系列在地图上的位置 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 算子的实现路线

**核心问题**：同一份契约有哪几种做法，各在什么时候选？相邻的几步由谁合进一个 kernel，三种办法各要交什么？

**结论**：分两个问题答。kernel 从哪来，有三条路线：原语组合（用后端已有的）、直接手写（自己写）、调外部库（别人写好的）。怎样和前后的算子融合、少读写几遍显存，有三种办法：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子。先用原语写参考实现，它总是要有的；不在每步都跑的热路径上的计算到此为止。矩阵乘、attention、MoE 专家计算这类贴着硬件代际的算子，库里有就调库。归一化、激活、量化这类带宽受限的小算子，开编译时用原语写、交给编译器自动融合，因为融合比单点快重要；编译器生成的不够快，或者不开编译而这一段在热路径上，才手写。手写或库里的 kernel 打断了前后的融合时，再补一个融合 kernel，用融合 pass 按模式换进图，或在模型代码里直接调。合进一个 kernel 能省，是因为这三步的依赖都在同一行之内，中间结果不用写回显存再读出来。三种办法要交的东西不同：编译器自动融合什么都不用交，前提是各步都是它看得见的原语；按模式替换要交一个融合 kernel 和一个模式，两者都要开编译；直接调要交一个融合 kernel 和表里的一行，不开编译也生效。

**必记**：

- 路线和融合办法是两个独立的选择。编译器自动融合只对原语组合有效；「图上按模式替换」自己不产出 kernel，它把手写的或库里的融合 kernel 接回编译图。
- `fused_add_rms_norm` 注册在 `CompositeExplicitAutograd` 键上，AOTAutograd 不拆它：融合 pass 先按整节点匹配，剩下的才由 `VllmIRLoweringPass` 展开。
- 两种手写融合办法各拿什么当键：融合 pass 的 `FUSED_OPS` 用（量化方式，有没有加残差），模型代码里 `maybe_fused_act_quant` 查的 `_FUSED_ACT_QUANT` 用（激活类型，下游的量化键）。
- 「加残差 + RMSNorm + 静态 FP8 量化」在 T = 64 时：CPU eager 追踪到 16 次 ATen 调用，逐步物化 21.75 MiB；融成一个 kernel 1.75 MiB；两个手写 kernel 2.75 MiB。这些是按主体张量单次读写估算的读写量，不是实测。
- 调外部库交三样：一层薄封装、版本钉、能力声明。库里的 kernel 对编译器同样不透明。
- 用哪种语言手写，在[《Kernel DSL 的版图》](/kernel-dsl-landscape-one-gemm-nine-ways.html#十一怎么选)：每多一种技术栈，就多一套构建或 JIT 预热、测试、调优配置和能看懂它的人。
- 判断一段计算走哪条：先问它在不在每步都跑的热路径上，再看耗时由搬多少字节决定（归一化、激活、量化）还是由运算量决定（矩阵乘、attention）。
- 这些做法都是算子级的；把整个模型导出给 TensorRT、ONNX Runtime 是整图级的另一类，vLLM 不走。

**常见误解**：「手写 kernel 一定比编译器生成的快」——只在它单独跑的时候成立；一个不透明的手写 kernel 会挡住编译器的跨算子融合，「快不快」要放到整张图上算，这笔账在[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)。另一个：「三条路线只能选一条」——同一张图里各段可以走不同的路线，参考实现则总是要有的。

原文：[《算子的实现路线》](/operator-implementation-routes.html)。

### 2. 无状态小算子——RMSNorm、激活与 RoPE

**核心问题**：同一个公式，两份实现算出来的数不完全一样，什么样算对？同一个 RMSNorm，vLLM 开编译时默认用参考实现，不开时默认用手写 kernel，为什么？

**结论**：算对的标准是和基准的差不超过 atol + rtol × 基准值，不要求逐位相等：同一个公式换一种舍入顺序，结果就会差一格，两种都符合公式。默认值不同是因为开编译时有融合可做，不开时没有：不开编译时参考实现只能按原语逐个执行，`rms_norm` 是 8 个 kernel、每元素 36 字节，手写的 `vllm_c` 是 1 个 kernel、4 字节，单点快就是全部，默认名单是 `["vllm_c", "native"]`；开编译时参考实现的原语被替换进图，Inductor 能把加残差、RMSNorm 和后面的量化融成一个 kernel（每元素 7 字节），若选 `vllm_c`，换进图的是不透明的外部调用，整段变成两个 kernel、11 字节，所以默认名单是 `["native"]`。

**必记**：

- 这一类的两个特点：不绑权重布局、不绑跨步状态，「用哪个实现」哪个时间点定都行；每个元素只做几次运算，耗时由搬多少字节决定。
- 一行怎样分给线程：三种 kernel 都是一行交给一个线程块。RMSNorm 有规约，线程各算一段平方和，要在块内合成一个；SwiGLU 的激活和 RoPE 没有规约，线程各算各的，RoPE 还要按位置从 cos / sin 表里取一行。
- 「算对」的定义：每个元素与基准的差不超过 atol + rtol × 基准值。`[1, 2, 3, 4]` 一行的第三个元素，两种舍入顺序得到 1.859375 和 1.8671875，相差 bf16 的一格 0.0078125；bf16 的容忍度在 1.86 附近允许上下各 3 格。
- 最小实现就是参考实现：七行 PyTorch 原语，和 vLLM 里 `ir.ops.rms_norm` 的那一份相同。它是语义、兜底，也是开编译时交给编译器融合的原料。
- 现有实现按路线分三类：原语组合是 `native`，开编译时由 Inductor 融合成一个 kernel；直接手写是 `vllm_c`（一行交给一个线程块的 CUDA kernel），以及把加残差、量化做进去的融合 kernel；调外部库是 Oink 与 AITER。`vllm_c` 不算外部库：它的 kernel 在 vLLM 自己的 `csrc/` 里。
- 例外：块量化的 FP8 模型在 H100 上自动打开手写的量化 kernel，`RMSNormQuantFusionPass` 随之打开，把融合补回来。v0.35.0 的 `LlamaMLP.forward` 用 `maybe_fused_act_quant` 直接调「激活 + 量化」的融合 kernel：融合正在从编译器 pass 挪进模型代码，代价是每个模型、每种硬件各写一份。
- 测试：原语写的参考实现当基准，每个实现做四项比对（和参考实现比、经过选择与直接调用逐位相同、不支持的参数被拒绝、`weight` 为空等于全 1），H100 上参数化出 180 组；另有 `opcheck`。
- 同一类的激活与 RoPE：`SiluAndMul` 不经过 vLLM IR，`forward_cuda` 直接调 `_C.silu_and_mul`；`SwigluStepAndMul` 的 Triton kernel 直接启动、不注册；`GeluAndMulSparse` 和 RoPE 经过 IR。换一个同类的算子，公式、原语实现、kernel 换掉，「算对」的定义、开不开编译的那笔账、测试的做法都不变。

**常见误解**：「两个实现的输出差一格，一定有一个错了」——两种舍入顺序都符合公式，所以契约里要有容忍度。另一个：「手写的 RMSNorm 更快，所以默认都该用它」——开编译时它把前后的融合打断，两个 kernel 读写 11 字节，不如融成一个的 7 字节。

原文：[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)。

### 3. 算子接入——把 kernel 接进 PyTorch 和 vLLM

**核心问题**：一个写好的 kernel，怎样让 Python 调到它，什么情况下必须注册成 PyTorch 算子？同一行 `self.act_fn(x)`，在 CUDA、ROCm、CPU 上各走到哪个方法，是什么时候定下来的？一个新实现用什么证据证明它没算错？

**结论**：Python 入口有三种：C++ / CUDA 写的 kernel 注册成 PyTorch 算子，按 `torch.ops.<命名空间>.<名字>` 调；Triton 这类 Python DSL 写的 kernel 本身就是 Python 对象，`kernel[grid](…)` 直接启动；外部库的 kernel 由它的 Python 包提供，import 后调。必须注册的只有两种情况：kernel 是 C++ / CUDA 写的；或者要让它带着 schema 出现在 `torch.compile` 的图里，编译器要知道它改写了哪个参数、输出什么形状，这时 Python 函数也要登记（vLLM 用 `direct_register_custom_op` 或 `torch.library.triton_op`）。走到哪个方法在构造时定：`CustomOp.__init__` 调 `dispatch_forward` 选一个方法存进 `self._forward_method`，之后每次 `forward` 直接调它。`custom_ops` 没启用 `silu_and_mul` 时（开编译时的默认），任何平台都是 `forward_native`；启用时（不开编译时的默认），CUDA 是 `forward_cuda`，ROCm 是 `forward_hip`（基类里转调 `forward_cuda`），CPU 是 `forward_cpu`（POWERPC 上转调 `forward_cuda`，其余转调 `forward_native`）。证明没算错靠比对：先断言选中的确实是要测的实现，再和参考实现逐元素比，差在容忍度内；经过选择调用与直接调用逐位相同，不支持的参数被拒绝；注册成算子的再跑 `opcheck`，查 schema、Fake 实现和真实实现是否一致。

**必记**：

- 一个算子要交六样：契约、实现、选择、与编译器的接口、测试、交付。`_C.silu_and_mul` 在 PyTorch 这一侧占五样：schema（`csrc/torch_bindings.cpp`）、挂在 `CUDA` 键上的实现（`csrc/activation_kernels.cu`）、Fake 实现、测试（`tests/kernels/core/test_activation.py`）、交付（`_C_stable_libtorch`）；第六样「选择」是 vLLM 的 `CustomOp`。
- schema 写明谁会被改写：`Tensor! result` 加 `-> ()` 是调用者分配输出。Dispatcher 按张量所在的设备查到函数，一格只放一个，不管哪个实现更快。
- Fake 实现：只改写参数、没有返回值的算子不用写；返回新张量、又只挂了后端键的必须写，否则编译时报错。
- Python 函数进编译图的三种样子：调库的函数用 `direct_register_custom_op` 登记成一个不透明节点；整个 attention 的前向包成一个不透明的 `unified_attention_with_output`；用 `torch.library.triton_op` 登记的 Triton kernel 对编译器可见。
- `CustomOp`：构造时选一次，前向里 0 次平台判断；v0.35.0 的 `vllm/` 下有 46 个这样的类。选的时候先按类名查 `op_registry_oot`，树外插件可以用 `@CustomOp.register_oot` 换掉整个类。
- `SiluAndMul` 的每个方法就是一次调用；`RMSNorm` 的平台方法几乎都汇到 `forward_native` 里的 `ir.ops.rms_norm`，`forward_cuda` 只在批不变模式下调专门的 kernel。
- `custom_ops` 的打底值跟着编译变：开编译是 `none`，不开是 `all`；部署者用 `+名字`、`-名字` 单个开关。
- vLLM IR 已弃用，留下两条做法：拿一份原语写的参考实现当基准；实现自己声明能力，选择的一方按顺序取第一个能用的。
- 三类检查各挡一种错：数值比对挡算错，对选择的断言挡转发和能力声明的错，`opcheck` 挡登记和编译期元数据的错。
- stable ABI 让 `.so` 不随 PyTorch 版本重编。
- 缺一样不会马上出错，要到加实现、换平台、开编译、升版本时才暴露：没有参考实现，新实现只能和老 kernel 对拍；选择写进 kernel 或模型代码，部署者配不了、看不到。

**常见误解**：「kernel 写完、注册成 PyTorch 算子就算接进 vLLM 了」——模型代码不直接调 PyTorch 算子，还隔着按平台分方法的 `CustomOp`，而且开编译时默认整类停用、走原语。另一个：「Python 要调一个 kernel，先得把它注册成 PyTorch 算子」——Triton 写的 kernel 直接启动，`SwigluStepAndMul.forward_cuda` 用的 `_swiglustep_and_mul_kernel` 就没有注册。还有：「测试里直接调 `layer(x)` 就测到了手写 kernel」——默认配置下选中的是 `forward_native`，不打开 `custom_ops` 就测不到。

原文：[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)。

### 4. 低比特线性层

**核心问题**：低比特线性层为什么必须在加载模型时就定下用哪个 kernel，运行中不能换？自己写一个低比特线性层 kernel 接进 vLLM v0.35.0，要实现哪几个方法，各在什么时候被调？

**结论**：因为每个 kernel 要求权重按它自己的方式排在显存里，而重排是不可逆的一次性操作。选中 kernel 之后，`process_weights_after_loading` 把 checkpoint 布局的权重（GPTQ 是沿输入维每 8 个 4 bit 数装一个 int32）排成这个 kernel 的布局：Marlin 排成 16 × 64 的 tile，Machete 按 64 × 128 的块预打包，Triton W4A16 改成沿输出维打包。之后显存里只有这一种布局，别的 kernel 读不了；想在运行中换，要么重新加载并重排，要么同时存两份（Llama 3 8B 的 4 bit 线性层权重一份约 3.5 GB）。选择只看形状、类型、`group_size` 等配置，不看权重数值，所以在构造层、权重还没读进来时就能做。要实现四个方法：`is_supported` 和 `can_implement(config)` 是类方法，选择函数遍历候选表时被调，各返回（能不能，不能的理由）；`process_weights_after_loading(layer)` 在权重加载完之后每层调一次；`apply_weights(layer, x, bias)` 每次前向被调。然后把类加进 `kernels/linear/__init__.py` 里对应的候选表，树外用 `register_linear_kernel` 追加到表尾，前面的候选能做就轮不到它。

**必记**：

- W4A16：4 bit 整数加每组一个 scale，对称量化存 q + 8（类型 `uint4b8`），`group_size` 是沿输入维多少个权重共用一个 scale；W8A8：权重和激活都是 int8 或 FP8，各带 scale，算子叫 scaled_mm。
- int8 和 FP8 哪个更准看激活的分布（K = 256、N = 64，整个张量一个 scale）：没有异常值时 int8 误差 0.0117、FP8 0.0383；前 2 个通道乘 50 之后 int8 变成 0.0502（23.14% 的激活被量化成 0），FP8 是 0.0258。
- 最小实现四步：解包、减偏置、乘 scale、矩阵乘。读错打包布局不报错，只是结果错。
- 最小 Triton kernel 的分工与难点：一个 program 算输出的一个 `[BLOCK_M, BLOCK_N]` 块，grid 是 `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))`，沿 K 每轮读一块 int32，在寄存器里解包、减 8、乘本组 scale，再 `tl.dot` 累加进 fp32。难点是解包放在哪一层：放在 kernel 外要把解包后的权重写回显存再读一遍，`qkv_proj` 一步搬 113.6 MB，比不量化的 50.3 MB 还多；放在 K 循环里只搬 13.0 MB。约束是一个 K 块不跨组（`group_size % BLOCK_K == 0`），跨了只读一行 scale，结果错而不报错。
- `qkv_proj` 的 `qweight`：GPTQ checkpoint 是 `(512, 6144)`，Marlin 是 `(256, 12288)`，Triton W4A16 是 `(4096, 768)`，字节数都是 12,582,912。
- 九张候选表共 110 个条目，专用的在前、通用的在后。同一个 GPTQ 4 bit checkpoint：H100 选 Machete（它要求算力正好是 90），A100 和 B200 选 Marlin。Humming 是外部包 `humming-kernels` 里的实现，九张表的 CUDA 列表里各有一个类，算力 90 时被挪到 Marlin 前面。
- 部署者选格式看三件事。一是这一步受访存还是受算力限制：`qkv_proj`、M = 8 时三种格式都受访存限制，访存下界 BF16 15.07 µs、W4A16 3.92 µs、FP8 7.55 µs；M = 4096 时都受算力限制，W4A16 仍在 BF16 的 Tensor Core 上算，算力下界 208.45 µs 不变，FP8 降到 104.17 µs；M = 164 是 W4A16 与 FP8 谁更快的分界。二是硬件：FP8 的 W8A8 从 compute capability 89（Ada）起，按块 FP8 的专用 kernel 从 90 起，FP4 的 W4A4 从 100（Blackwell）起；只量化权重的后备从 Turing 起就有，「checkpoint 能加载」和「能用上低精度的 Tensor Core」是两回事。三是激活有没有异常值：有时 FP8 比 int8 稳。
- 表尾放了必定成功的兜底之后，排在它后面的候选自动选择轮不到（NVFP4 表里的 Humming）。
- 看每层选中了谁：默认日志的汇总表里就有类名；排在前面的为什么没选上，日志里没有，要拿这一层的配置代进 `can_implement` 推。
- 测试三类：重排和 Python 参考逐元素相等，矩阵乘和「激活 × 解量化后的权重」比，选择测期望的类名。

**常见误解**：「量化线性层就是先解量化成 bf16 再做普通矩阵乘」——真实 kernel 把解包、乘 scale 和矩阵乘合进内层循环，解量化后的权重不落显存；只有四种新格式的模拟实现才这样做。另一个：「W4A16 让 prefill 也变快」——它只减少读的字节，乘加仍在 BF16 的 Tensor Core 上做，受算力限制的 prefill 下界不变。还有：「候选都做不了会退回一个慢的实现」——W4A16、int8、FP8 的表里没有兜底，构造模型时就抛 `ValueError`。

原文：[《低比特线性层》](/low-bit-linear-layer-operators.html)。

### 5. LoRA：按请求挂不同 adapter 的线性层

**核心问题**：LoRA 线性层绑了什么，哪些在加载时定、哪些每一步才定？自己写一个 LoRA kernel 接进 vLLM v0.35.0，要实现哪些接口，怎样被用上？

**结论**：绑两样：每个请求各自的 adapter 权重，和这一步每行该用哪个 adapter。前者在启动时按槽位分配：每个带 LoRA 的层构造时分配 `max_loras` 个槽位，每片按 `max_lora_rank` 留宽（`create_lora_weights`），adapter 第一次被用到时 `activate_adapter` 逐层 `set_lora` 拷进空槽位，rank 小的补 0、缩放系数 s 在加载时乘进 B；槽位满了按 LRU 换出。后者每步定：`make_lora_inputs` 把每个请求的 `lora_int_id` 按 token 数展开，`convert_mapping` 翻成槽位号（不挂为 −1），`LoRAKernelMeta.prepare_tensors` 排序、计数得到 kernel 的编号表。选哪种 kernel 只看平台，在构造 LoRA 管理器时定一次。v0.35.0 没有 LoRA kernel 的候选表和登记函数：新平台写一个 `PunicaWrapperBase` 的子类，实现 `add_shrink`、`add_expand`、`add_lora_embedding`、`add_lora_linear`、`add_lora_logits`、`apply_lora_full_linear` 六个方法（要额外元数据时覆盖 `update_metadata`，支持 MoE 时再实现四个 MoE 方法），在平台类的 `get_punica_wrapper()` 里返回它的全限定名；所有 `*WithLoRA` 层前向时先调基座的 `quant_method.apply`，再调 wrapper 的 `add_lora_linear`。同一平台上换 kernel 要改 wrapper 本身；MoE 专家实现要混入 `LoRAExpertsMixin`，写法在[《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#6-让它支持-lora)。每步变化的张量要预分配、原地写，判断放在主机张量上，才能进 CUDA Graph 和编译图。

**必记**：

- 公式 $$y = xW + s \cdot (xA)B$$，基座整批共用，A、B、s 每个请求不同，也可以不挂。Llama 3 8B、rank 16 时 LoRA 的计算量是基座的 0.60%：难处不在算力，在每一行乘的矩阵不同。
- 四种算法：按请求循环、按连续段（SGMV）、按 adapter 分组、每行取自己的（BGMV），矩阵乘次数依次是请求数 × 2、段数 × 2、adapter 数 × 2、恒为 2 次批量矩阵乘；结果在容忍度内相等，不逐位相等。
- 槽位布局：`lora_a_stacked` 每片 `[max_loras, 1, max_lora_rank, in]`，`lora_b_stacked` 每片 `[max_loras, 1, out, max_lora_rank]`；`qkv_proj` 三片、`gate_up_proj` 两片。rank 8 的 adapter 放在 `max_lora_rank = 64` 的槽位里，计算量是它本身的 8 倍。
- 最小 Triton kernel 的分工与难点：shrink、expand 各一次启动算完所有组；难点是每组行数每步都变，grid 却要在启动前定。把排序索引表（按槽位排好的行号、每组的槽位号、起点、行数）交给 kernel，grid 按（组内 M 块，第二维，组）开满，槽位号是 −1 或行数不够的 program 直接返回，不用把行数读回主机；按行号间接取 `x`、按槽位号直接读 A、B，都不复制；四种掩码管组尾、`in`、rank、`out` 不整除块长；shrink 的第二维做 split-K。
- vLLM 在 CUDA、ROCm 上用两个 Triton kernel：稳定排序得到按槽位排好的行号表，grid 第三维遍历组，每个线程块按行号从原矩阵取行，`x` 不搬动；shrink 沿 `in` 做 split-K、原子加进 float32 缓冲区，expand 要等 shrink 全部加完，所以分两次启动。CPU 用 PyTorch 原语，XPU 用外部包的 BGMV kernel，整批一个 adapter 且 token 数 × rank 不小于 8192 时改用 dense GEMM。
- 槽位显存在启动时一次分配：Llama 3 8B、rank 16、bf16，一层每个槽位 2.5 MiB，32 层 80 MiB；`max_loras` 设成 8 是 640 MiB，和实际加载了几个 adapter 无关，KV cache 只能用剩下的。
- S-LoRA（arXiv 2311.03285）走另一条路：adapter 平时放在主机内存，GPU 上 adapter 与 KV cache 共用一个页池，一页是一个长 H 的向量，rank r 的 A 占 r 页，按真实 rank 分、不补 0，kernel（MBGMM、MBGMV）按页表取权重。`max_lora_rank = 64`、8 个槽位时槽位区 2.5 GiB，实际多是 rank 8 时只要 320 MiB。adapter 成千上万、rank 差别大、显存是瓶颈时选统一分页；adapter 少、rank 相近、要 CUDA Graph 时选固定槽位，vLLM v0.35.0 和 SGLang v1.0.1 都是固定槽位，SGLang 的 `csgmv` 按真实 rank 屏蔽补 0 的列，省计算不省显存。
- `from_layer` 在基座权重处理完之后把层换成 23 个 `*WithLoRA` 之一，所以 LoRA 层包住的是已经按选中 kernel 重排好的低比特层。LoRA 一侧要原始 bf16 激活，`requires_unquantized_input = True` 让前一个算子不提前量化。
- CUDA Graph：编号表和槽位预分配、原地写；grid 第三维默认固定为 `max_loras + 1`，按 0 和 `max_loras + 1` 两档捕获。
- 训练时只训一个 adapter：基座冻结后本来不用存输入，A 的梯度又要用它，于是整个 `x` 又存回来，见[《带反向的算子》](/operators-with-backward.html#6-挂上-lora多存一份输入)。
- 测试和逐 adapter 循环的参考比：kernel 测试 bf16 `rtol = atol = 6e-2`，层测试 bf16 `rtol = 3e-2`、`atol = 2e-2`；「不挂」的行要单独验和基座一致。

**常见误解**：「一批里挂的 adapter 越多，kernel 启动次数越多」——按请求、按段的做法是这样，vLLM 的 Triton 实现无论几个 adapter 都是 shrink、expand 各一次。另一个：「槽位显存随加载的 adapter 数涨」——启动时按 `max_loras × max_lora_rank` 一次分配，之后换 adapter 只是往槽位里拷。

原文：[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html)。

### 6. attention 后端与 KV cache（上）——KV 怎样排、写、读

**核心问题**：为什么换 attention 实现要整个后端一起换？一个 GPU kernel 怎样在分页的 KV cache 里直接找到一个请求的全部历史？

**结论**：因为 attention 的 kernel 读的是一块跨步存在、由别的调用写好的显存，它对这块显存有四方面的假设，换 kernel 时这些假设都会变：形状与布局（K、V 拼在一个格子里、每个 head 内各一段、各一个平面，还是只有一个潜向量）、写入函数（必须按读取 kernel 认的排法写）、每步的元数据（FlashAttention 第 3 版要调度表，FlashInfer 的原生 wrapper 要压缩行格式的块号表和提前 `plan`，FlexAttention 要掩码）、对 CUDA Graph 的支持程度。KV cache 启动时按选中后端的要求分配一次，运行中不能改。kernel 直接读分页历史靠两级间接寻址：第 i 个历史 token 在第 i // 块大小 列，`block_table[请求, 列]` 给出块号，块号再换算成这一页 K、V 的地址；一页一页读进寄存器，边读边做 online softmax，不先拼成连续历史。

**必记**：

- 四个名词：block、块大小、`block_table`（请求的第几块是哪个物理块）、`slot_mapping`（本步每个 token 写到哪个 slot）。slot = 块号 × 块大小 + 块内偏移。
- v0.35.0 的约定：全模型一块缓冲区，每层是它上面的一个视图，逻辑形状 `[B, H, N, C]`，物理布局六种之一、全模型统一；后端通过 `customize_spec`、`supported_kv_cache_layouts`、`get_supported_kernel_block_sizes` 提要求。
- 最小 Triton kernel 的分工与难点：decode 时一个 program 负责（请求，query head），grid 是（请求数，query head 数）。难点是读：kernel 里先用（请求，页号）查 `block_table` 得物理块号，再按步长算出这一页 K、V 的地址，一页一页直接读，不先拼成连续历史；看不到全部分数就没法算 softmax，所以边读边维护 m、l、acc（online softmax）。GQA 按 `h // GROUP` 读 KV head，不复制；最后一页里超出 `seq_len` 的位置分数设成 −∞。
- FP8 与 NVFP4 KV cache：按张量的 `k_scale`、`v_scale` 是静态的，来自 checkpoint，没有就取 1.0。读取有两种做法：读入时乘 scale 反量化，或者把 Q 也量化成 FP8、把 scale 并进分数和输出。NVFP4 KV cache 只有 `FLASHINFER` 支持。
- 滑动窗口与 prefix caching：滑动窗口层和全注意力层分在不同的 KV cache 组，每组一张块表、一份 `slot_mapping`，窗口外的块换成 0 号块；prefix caching 按整块命中、最后一个 token 一定重算，命中的 token 不进本步的 query。

**常见误解**：「KV cache 每层各分配一块」——v0.35.0 里是全模型一块缓冲区，各层取视图。另一个：「FP8 KV cache 不带 scale 也一样准」——没有 `k_scale`、`v_scale` 时取 1.0，数值小的层误差会大很多。

原文：[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html)。

### 7. attention 后端与 KV cache（下）——怎样选、怎样接进 vLLM

**核心问题**：启动时 vLLM 怎样在几十个后端里选中一个，选不到会怎样？一个后端要交出哪几样东西，各在什么时候被调用？

**结论**：启动时选一次：平台按 GPU 型号给一张优先级表，表里每个后端的 `validate_configuration` 拿这一层的配置逐项查，全部查完，取最靠前的合格者；一个都不合格或指定的不合格都抛 `ValueError`，因为 KV cache 要按选中的后端分配，悄悄换一个等于换掉整块显存的排法。一个后端交三个类：`AttentionBackend` 的子类只有类方法，声明能力并对 KV cache 提要求，在层构造时的选择和启动时的 KV cache 规划里被调；`AttentionMetadataBuilder` 的子类每组配置相同的层一个实例，每步在模型前向之前被调一次 `build`；`AttentionImpl` 的子类每层一个实例，每步被调一次 `do_kv_cache_update` 和一次 `forward`。

**必记**：

- 选择发生在 `Attention.__init__`：输入只有配置（`AttentionSelectorConfig` 的 19 个字段），平台给优先级表，每个后端的 `validate_configuration` 说行不行。H100 上默认 `FLASH_ATTN`，B200 上默认 `FLASHINFER`。全部问完再选，所以 debug 日志里每个被拒的后端都有理由。
- CUDA Graph 的三条约束：每步变化的张量只能原地改写内容；补齐的行不能影响结果；`forward` 里不能有随数据变的 Python 分支，看数据才能定的事放进 `build`。
- `_cudagraph_support` 有四个级别，全模型取最低的；新后端先设 `NEVER`，再把 `forward` 里的分配和随数据变的分支挪进 `build`，逐级提高。
- 自己写的读取 kernel 可以从现成的后端继承：`LAB_ATTN` 的三个类继承 `TRITON_ATTN`，纯 decode 的步用自己的 kernel，其余交给父类。父类声明过、自己没实现的能力要逐项改回假，否则带滑动窗口的层会选中它，结果错而不报错。
- 正确性测试：和连续历史上的参考实现比，块号打乱，默认 `atol` = `rtol` = 1e-2。

**常见误解**：「`--attention-backend` 换掉的只是算 attention 的那个 kernel」——连每步准备参数的代码、能接受的 KV cache 块大小和数据类型、对 CUDA Graph 的支持程度一起换。另一个：「指定的后端用不了会退回自动选择」——CUDA 上直接抛 `ValueError`。

原文：[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html)。

### 8. 线性注意力与 SSM（上）——递推式与 prefill、decode 两套 kernel

**核心问题**：同一个递推式，为什么 prefill 和 decode 要用两套 kernel？每个 token 都要先读旧状态、再改写它，一块里的几十个 token 怎么能同时算？

**结论**：两套 kernel 的原因是成本：逐 token 递推、一次性矩阵、按块三种算法结果相同，prefill 一次几千个 token，逐 token 要串行几千步且用不上矩阵乘单元，所以用按块（块内矩阵乘，块间只串行传一个状态，GDN 块长 64 时 4096 个 token 串行 64 步）；decode 每个请求只有 1 个 token，单步 kernel 一次做完「读槽位、更新、写回」。两套 kernel 读写同一个槽位，所以能接力。一块里的 token 能同时算，是因为「先读旧值再改写」可以整块写成一个下三角方程组：每个 token 要减去的旧值，等于块起点状态给的一份，加上前面几个 token 刚写进去的贡献。把和块起点状态有关的部分拆出来，解方程组得到的 u、w 与起点状态无关，所有块可以同时解；沿块排队的只剩 $$U = u - wS$$ 和更新 $$S$$ 这两次矩阵乘。

**必记**：

- 线性注意力、Gated DeltaNet、Mamba2 都是「带衰减的线性注意力」：每个 head 一个定长状态矩阵，每个 token 先衰减、再写入、再读出；GDN 写入前先减去旧值。递推前还有一个宽度 4 的短卷积，conv_state 留最近 3 个输入。
- Mamba-1 与 Mamba-2 的分界在衰减的形状：Mamba-1（S6）的 $$A$$ 是 $$D \times N$$ 的矩阵，每个通道、每个状态维各有自己的衰减，块内项写不成矩阵乘，只能用并行前缀扫描，用不上 Tensor Core；Mamba-2 每个 head 一个标量衰减，块内是 $$(CB^\top) \circ \Gamma$$ 再乘 $$\Delta x$$，两次矩阵乘。vLLM v0.35.0 已不支持 Mamba-1 架构的模型。
- 块内衰减比要先掩码再取指数：$$j > i$$ 那一半取指数后大于 1，块长 64、每个 token $$g = -2$$ 时 190 个上溢成 inf，乘掩码得 NaN；末状态是对的，输出第 0 到 18 行全成 NaN，只比末状态的测试抓不到。先 `masked_fill(-inf)` 再取指数，右上角是精确的 0，前向反向都干净。把块起点状态拆出 u、w 后，解方程组的一步所有块可以并行，串行的只剩 $$U = u - wS$$。
- 最小 Triton prefill：拆成三个 kernel：第一个解出每块的 u、w，各块同时做；第二个一个 program 走完一个请求一个 head 的所有块，沿块传状态，并存下每块开始时的状态；第三个算输出，各块又可以同时做；和 CPU 参考比输出、末状态和每块开始时的状态。
- 最小 Triton decode：只做一步。一个 program 负责（请求，value head，$$d_v$$ 方向的一段 `BV` 行），按 `state_indices` 找槽位，补齐行指向 0 号空块就早退；`[BV, BK]` 的状态块读进寄存器、转 fp32、衰减、写差额、读出、原地写回，中间不落显存；$$d_k$$、$$d_v$$ 不是 2 的幂时靠掩码挡住越界的行列。
- 现有实现：GDN 的 kernel 改写自 flash-linear-attention（Triton，分块六步），Mamba2 的改写自 state-spaces/mamba（Triton，SSD 五步），另有 FlashInfer、CuTe DSL、AITER、HIP、SYCL、CPU 几套；vLLM 不依赖 pip 上的 `fla`、`mamba_ssm`。
- 选择分两层：`MambaAttentionBackendEnum` 的 4 个成员一对一定后端；GDN prefill 由 `--gdn-prefill-backend`（默认 `auto`）定，H100 和满足条件的 10.x、12.x 上 $$d_k = d_v = 128$$ 时选 FlashInfer，MI300 一类选 AITER FlyDSL，gfx1151 选 HIP，其余用 Triton；纯 decode 用 FLA 的 packed decode；Mamba2 的开关不满足条件时报错，GDN 显式指定的不满足时告警后退回 Triton。

**常见误解**：「线性注意力层也像 attention 一样，选不到 kernel 就报错」——GDN 和 Mamba2 都有 Triton 写的通用实现兜底。另一个：「能按块的递推，Mamba-1 也能用」——按块的前提是一个 head 的所有通道共用同一份衰减，Mamba-1 不满足。

原文：[《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html)。

### 9. 线性注意力与 SSM（下）——状态的存放、回退与接入

**核心问题**：这类层和 attention 后端一样要连「状态布局 + 每步元数据」一起交，它们差在哪里？状态每步都被覆盖，prefix caching 和投机解码要回到过去的某个时刻，怎么办？

**结论**：相同的是三样一起交：一种状态布局（从 KV cache 池里分页）、每步由 builder 建的元数据（哪些请求 decode、哪些 prefill、各自的状态槽位）、按这两样读写的 kernel，换实现要一起换。差别有四点：状态定长，不随序列增长，不开 prefix caching 时每个请求只占 1 块；每步原地改写，不是追加；后端只有声明类和 builder，计算写在层里，层类型一对一决定后端，不走优先级表，kernel 在层的构造函数里按平台和开关选，有 Triton 兜底；prefill 和 decode 是两套 kernel，读写同一个槽位。回到过去，要么存一份过去的样子，要么能重新算出来：prefix caching 在块边界把状态拷成快照，命中时从快照接着算；投机解码给每个草稿 token 留一个槽位，验证完从被接受的最后一个槽位继续；实验性的 ReplaySSM 只把每步写进状态的量追加进一个环，用时从检查点重放。KV cache 不需要这些，截断到第 i 个 token 就是那时的样子。

**必记**：

- Qwen3-Next（48 层，36 层 GDN、12 层 attention）：一个 GDN 层一个请求的 conv_state 是 `(3, 8192)`、ssm_state 是 `(32, 128, 128)`，合计 1,097,728 字节，约 1.05 MiB，相当于一个 attention 层 536 个 token 的 KV；36 层 GDN 共 37.7 MiB，与上下文长度无关。
- 状态和 KV cache 共用一个块池，各组的页必须一样大：Qwen3-Next 上 attention 的 `block_size` 从 64 调到 576，GDN 页补齐 7.46%。
- 覆盖写的状态回不去：prefix caching 时 `mamba_block_size` 等于 attention 的 `block_size`，跨块时先把状态拷进新块、旧块留作快照，prefill 切在块边界上；投机解码给每个草稿 token 留一个槽位，下一步从第 `num_accepted_tokens − 1` 列读。
- ReplaySSM：环攒满或走到块边界才写回整份状态，平时省掉了每步对整份状态的写；用 KDA 的模型上 `--use-replayssm` 只能和投机解码一起开，单独开会报错。
- CUDA Graph：这类 builder 声明 `UNIFORM_BATCH`，混合模型里只要有一个 GDN 层，整图重放只用于纯 decode 的 batch；混合 batch 里这类层的注册算子在图外执行。
- 接进 vLLM：层继承 `MambaBase`，给出状态的形状、类型和 `mamba_type`；模型类实现 `IsHybrid`；计算包成注册过的算子，加进断点列表。
- 测试：单步 kernel 同时比输出和写回的状态；分块对逐 token 递推，切段对不切段；prefill 接 decode 和一口气算完一致；分块 kernel 中途导出的检查点要逐位相等；整模型开、关 prefix caching 输出相同。

**常见误解**：「prefix caching 对这类层和 attention 一样，直接引用前面的块」——KV cache 是追加写的，递推状态是覆盖写的，只能在块边界提前存快照，命中时取最近的一份。另一个：「状态定长，所以一定比 KV cache 省」——一个 GDN 层的状态相当于 536 个 token 的 KV，短请求上反而更大。

原文：[《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html)。

### 10. MoE 层（上）——算什么、怎样分段、现有实现

**核心问题**：一个 MoE 层算什么，怎样从逐个专家循环变成一次 kernel 启动做完所有专家的矩阵乘？vLLM 把这一层拆成哪几段，相邻两段靠什么对上，现有的专家实现差在哪里？

**结论**：路由先在所有专家上给 token 打分，选出分数最高的 top_k 个专家和各自的权重；token 只在选中的专家里算 FFN，结果按权重相加。照公式逐个专家循环，kernel 启动次数随专家数线性增长，每次矩阵乘的行数还不同。fused 的做法是把 M × top_k 个（token，专家）对按专家稳定排序，让同一个专家的行挨在一起，一个 grouped GEMM kernel 做完所有专家的矩阵乘。vLLM 把一层拆成四段：路由、prepare（量化与分发）、专家计算、finalize（送回与合并），prepare 和 finalize 由同一个类实现。相邻两段靠三样东西对上：同为 Modular 或同为 Monolithic 接口；激活格式满足 `is_superset`（`Standard`、`BatchedExperts`、`PaddedStandard`）；专家类的 `_supports_parallel_config` 接受这种通信方式。加权求和由谁做，通过专家段交出的 `TopKWeightAndReduce` 对象商定。现有的专家实现差在三处：排序结果只交索引（Triton、Marlin）还是拷成按专家连续的缓冲（DeepGEMM、CUTLASS）；权重加载后要不要换摆法（DeepGEMM、Marlin、TRT-LLM 要换）；加权求和在专家段做还是交给 finalize（batched 版交给 finalize）。FlashInfer TRT-LLM 的 Monolithic 版连路由一起做。

**必记**：

- 7 个 token、4 个专家、top-2 的例子里算 14 次 FFN，全算是 28 次。
- 排序版比朴素版多三个索引数组：`order`（排序后第 p 行来自哪个展平下标）、`offsets`（每个专家行数的前缀和）、`inv`（`order` 的逆排列）；取输入用 `order // top_k`，还原用 `y_perm[inv]`。GPU 上每个专家的段还要补齐到块大小的整数倍，补位填 M × top_k。
- 分段之后 17 个 prepare/finalize 类和 `experts/` 下 44 个文件里的专家类各写各的，组合数从相乘变成相加。
- 「只交索引」省一次整块拷贝，kernel 每次取输入多一次间接寻址；「拷成连续缓冲」多一次拷贝和还原，矩阵乘读到连续的行。外部库的接口是定死的，vLLM 自己的 Triton kernel 选了前者。

**常见误解**：「MoE 层是一个 kernel」——是四段，每段有多种实现，靠接口、激活格式、并行配置三样东西对上；声明 `Standard` 的专家类接不住输出 `PaddedStandard` 的 prepare/finalize。

原文：[《MoE 层（上）——算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html)。

### 11. MoE 层（下）——选择、调参与接入

**核心问题**：一个 MoE 层同时绑着专家权重的布局、跨卡通信方式和本步的 token 数，「用哪个实现」这个决定是怎样拆成几次做的，各在什么时候做？要给 vLLM 加一种专家计算的实现，要写哪个类、实现哪些方法、在哪里登记？

**结论**：拆成两次。第一次在构造模型时：`quant_method.__init__` 调对应量化格式的 `select_*_moe_backend` 选出一个专家类，用到的是构造时就知道的东西：量化格式、平台和 GPU 型号、并行配置与跨卡通信方式；每个专家类用 `is_supported_config` 的 14 项检查回答能不能做。权重加载之后按选中的后端转换布局，`make_moe_kernel` 把 prepare/finalize 和专家对象拼成 `FusedMoEKernel`，专家实现从此不能再换。第二次在每一步：`TritonExperts.apply` 按本步 token 数调 `try_get_optimal_moe_config` 取分块参数，顺序是覆盖值、用户目录、`configs/` 下的调优 JSON（取最近的键）、默认配置；同样每步才定的还有要不要排序、行数少时要不要换一种矩阵乘的切法（swap-AB）、共享专家走哪种重叠顺序。每步的决定只能在不改变权重摆法和激活格式的范围内做，开了 CUDA Graph 时它们只在捕获时执行一次。加一种专家实现：写一个 `FusedMoEExpertsModular` 的子类（kernel 自己做路由的继承 `FusedMoEExpertsMonolithic`），实现九个方法：六个能力声明 `activation_format`、`_supports_current_device`、`_supports_no_act_and_mul`、`_supports_quant_scheme`、`_supports_activation`、`_supports_parallel_config`，以及每步用到的 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`；登记在 `fused_moe/oracle/` 下对应量化格式的文件里：后端枚举、`backend_to_kernel_cls`、候选表的位置、`--moe-backend` 名字的映射。

**必记**：

- 部署条件要先换算成 oracle 读到的输入：两个量化键、激活格式、并行配置、装了哪些库。
- 常见部署选到谁：FP8 分块在 H100 上只开张量并行是 `TritonExperts`，`ep_size` 大于 1 是 `FlashInferExperts`，DeepEP low-latency 时是 batched 版；在 B200 上是 TRT-LLM，用不用 all2all kernel 决定是 Monolithic 版还是 Modular 版；按张量的 FP8 在 B200 上默认都落到 Monolithic 版，在 H100 上是 `FlashInferExperts`。H100 上没有执行 NVFP4 激活量化的后端，NVFP4 模型被 Humming 或 Marlin 按 W4A16 跑。AMD 上默认落到 Triton，设了 `VLLM_ROCM_USE_AITER=1` 才用 AITER。
- 候选顺序的调整分三种情况：注释写了原因的（DeepEP v2 的补齐行、Hopper 上未量化的 FlashInfer kernel 比 Triton 慢、consumer Blackwell 的共享内存限制）；只写了偏好、没附基准的（Hopper 上分块 FP8「张量并行偏好 Triton、专家并行偏好 FlashInfer CUTLASS」，Humming 只在 9.0 上排到 Marlin 前）；只写偏好、但能从相关类的接口推出原因的（TRT-LLM 的 Monolithic 版排在 Modular 版前：它只接不用 all2all 的部署（FP8 和不量化的还接 `allgather_reducescatter`），排在前面不会让谁选不到 TRT-LLM；两者都答应时它连路由一起做，做的事更少）。
- 块大小跟着每个专家的平均行数 M × top_k ÷ E 走：同样 1024 个 token，Qwen3-Next（512 个专家选 10 个）平均 20 行、块取 32，Mixtral（8 个选 2 个）平均 256 行、块取 128。M × top_k × 4 不超过专家数时不排序。
- `--moe-backend` 指定的后端不支持时报错，不退回自动选择；自动选择走完候选表没人答应也报错。没找到调优文件时用默认配置并打一条警告。
- DeepGEMM 与 Triton 之间：默认开着 E8M0，scale 在加载时处理成 DeepGEMM 要的形式，`TritonOrDeepGemmExperts` 固定用 DeepGEMM；设 `VLLM_USE_DEEP_GEMM_E8M0=0` 之后才每步按形状选，N 不超过 512 或 token 少时用 Triton。
- MegaMoE 把分发、两次矩阵乘、合并放进一次 kernel 启动，是单独的一种层，不参加 14 项检查，用 `--kernel-config` 打开；代价是通信库、专家 kernel、量化格式绑在一起。
- 支持 LoRA：每行用哪一对 A、B 由（槽位，专家）一起定，要按这个键另排一次；w13 的增量在激活之前加，w2 的在加权求和之前加；专家类混入 `LoRAExpertsMixin`。
- 共享专家三种执行顺序：prepare/finalize 支持异步时在 `_finalize` 里发起合并之后、等它之前算（`MK_INTERNAL_OVERLAPPED`）；DeepEP high-throughput 的合并跑在通信 stream 上，DeepEP low-latency 把合并拆成「发」和「收」两次启动，共享专家排在中间。
- 组合测试把 prepare/finalize 类和专家类两两配对，和逐专家循环的 `torch_experts` 比，bf16、FP8、INT8 的容忍度是 3e-2。

**常见误解**：「MoE 层每步都在换实现」——专家实现构造时就定死了，每步换的只是分块参数这类不改变权重摆法的东西；`TritonOrDeepGemmExperts` 关掉 E8M0 之后能每步切换，是因为两个实现吃同一份权重，Triton 和 Marlin 之间就做不到。

原文：[《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html)。

### 12. 通信算子——all-reduce 及其与计算的重叠

**核心问题**：all-reduce 为什么不能像线性层、attention 那样在启动时就定下实现？all-reduce 已经能按消息大小挑最快的实现，为什么还要把它拆成两半？

**结论**：线性层和 attention 的实现绑的是持久的东西（重排过的权重、按后端要求分配的 KV cache），启动时就有，定了之后换不了。all-reduce 绑的是本次输入的属性：最优实现取决于消息字节数，Llama 3 8B 上从 1 个 token 的 8 KiB 到 8192 个 token 的 64 MiB，跨四个数量级；小消息要固定开销小的实现，大消息要带宽利用高的实现。消息大小每步都在变，所以所有候选在启动时建好、常驻，`CudaCommunicator.all_reduce` 每次调用按固定顺序逐个问 `should_*`，第一个答应的执行。挑到最快的实现，通信仍然排在 GEMM 之后、下一次计算之前。拆成 reduce-scatter 和 all-gather（序列并行）有两个好处：中间逐 token 的加残差、RMSNorm 每张卡只做 T/n 个 token；每块数据只有一个去向，GEMM 可以按同样的边界分块，算完一块传一块，把通信藏到计算后面。搬的字节数不变：all-reduce 本来就是 reduce-scatter 加 all-gather。

**必记**：

- 两级结构：启动时把这台机器上不可能用的候选排除，存成布尔值；每次调用在剩下的里面按输入选。顺序就是优先级，适用范围窄的排在前面。判断只读元信息，不碰 GPU。
- 数据在卡之间的三种走法：直接读对方显存（固定开销最小）；借交换机多播（大消息带宽高，要 NVSwitch），读时求和的是 PyTorch 对称内存，写时复制的是 FlashInfer；NCCL（什么都接）。`CudaCommunicator` 里有 8 个候选加一个 `torch.distributed` 兜底。
- 共享内存版的 all-reduce 要等两次：读之前等所有人放好，读完等所有人读完。少了后一次，会读到下一次调用的数，而且不报错。
- 一阶段每张卡从别的卡读 $$(n-1)S$$，两阶段读 $$2\frac{n-1}{n}S$$ 但多等一次：小消息用一阶段，大消息用两阶段，两张卡时读的一样多。
- 单机 H100、TP = 4、Llama 3 8B、不开编译：7、1000、2048、8192 个 token 依次走 FlashInfer、vLLM custom、PyTorch 对称内存、NCCL（pynccl）；换成 2 张卡，四种全归 FlashInfer。
- 默认部署（开编译、录 CUDA Graph）里：1–256 个 token 在编译时换成 all-reduce + RMSNorm 的融合 kernel，257–512 个在录图时选定，再多的每次调用都问。这是 4 张 H100 的数；融合的上限随卡数变，2 张卡时全部融合，8 张卡只到 64 个。
- 代价四项：每次调用多几次判断、所有候选的缓冲区常驻、同一个请求的结果可能随拼批对象而变（`VLLM_BATCH_INVARIANT` 管住）、测试矩阵变大。all-reduce 在 CUDA Graph 里，判断只在捕获每张图时走一遍，所以 `should_*` 只能依赖形状、dtype、卡数、拓扑。
- 重叠的三种做法：分解成几次小 GEMM 用两条 stream 交替（PyTorch 对称内存算子、Transformer Engine 的 `pipeline` / `ring_exchange`）；一个 kernel 里 GEMM warp 写 tile、通信 warp 用交换机规约（vLLM 的 `GemmRsAr`）；GEMM kernel 按信号读输入（PyTorch 的 `_async_input_mm`）。
- vLLM v0.35.0 没有通用的序列并行改写，由模型代码调 `sequence_parallel.py`；`GemmRsAr` 在启动、构造、每次调用三个时间点各被问一次，`should_run` 要求至少 128 个 token，MiniMax-M3 再加 1024 的门槛；`sp_all_gather_matmul` 要每卡至少 1024 个 token、不在捕获 CUDA Graph。门槛都是「token 数够多才融合」。

**常见误解**：「每步才定就是每步都真的走一遍判断」——开了 CUDA Graph 后 all-reduce 的判断变成每个捕获尺寸走一次。另一个：「把 all-reduce 拆成两半会多搬字节」——两半各自每个 rank 收发 $$\frac{n-1}{n}S$$ 字节，合起来就是 ring all-reduce 本身。

原文：[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html)。

### 13. 采样算子——每步按请求选实现

**核心问题**：每步才能定的选择写在哪里，代价是什么？投机解码的验证怎样保证输出的分布和不投机时完全一样？

**结论**：写在调用路径上：`Sampler.sample` 里的 `fused_sampler_eligible`，四个条件任一成立就不走融合采样（这一批没有任何请求开 top-k 或 top-p、有请求要返回处理后的 logprobs、有贪心请求、有请求显式带了 `seed`）；更外一层，`GPUModelRunner.sample` 看这一批有没有草稿 token，决定交给 `Sampler` 还是 `RejectionSampler`。判断只读 CPU 上的 NumPy 数组。代价是每步多几次 Python 里的判断、同一个请求的结果可能随拼批对象而变（带 seed 可以管住）、测试矩阵变大；采样在 CUDA Graph 之外，每步都真的执行这些判断。投机解码的验证用拒绝采样：位置 i 的草稿 token x 以概率 min(1, p(x)/q(x)) 接受；第一个被拒的位置从 max(0, p − q) 归一化后的分布重新抽，之后的草稿作废；全部接受再从下一个位置的 p 抽一个 bonus。一个位置输出 x 的概率是 min(p(x), q(x)) 加上「被拒的概率 × 剩余分布在 x 上的值」，两项之和正好是 p(x)。草稿差只降低接受率，不影响分布。

**必记**：

- 两条路：融合采样（FlashInfer 或 XPU 的一个 kernel 做完过滤和抽样）与分步采样（Triton 过滤 + Gumbel kernel）。选择全批一起定：一个请求不满足，整批走分步。
- Gumbel kernel 的噪声由（seed，位置，token 编号）散列得到，结果和 batch 里有谁无关；融合采样 kernel 的随机数不受每请求的 seed 控制。两条路统计等价，逐次的 token 可能不同。
- 采样之前的改写：model runner 里先屏蔽固定 token、应用结构化输出的 bitmask；`Sampler` 里依次是 logit bias、惩罚、屏蔽词、自定义 processor、思考预算、温度、min-p。它们只改 logits 的值，不影响融合采样的选择；融合 kernel 要保证 −∞ 的 token 一次都抽不到、大量 −∞ 时不出 NaN。
- bitmask 每个 int32 管 32 个 token：词表 70 时一行 3 个 int32。
- vLLM 用四个 Triton kernel 实现拒绝采样，复用 `Sampler` 的前处理和种子；一步里只要有一个请求带草稿 token，整批走 `RejectionSampler`，里面没有融合采样。
- 测试分四类：确定的部分逐位比、随机的部分做分布检验、同一个（seed，位置）可复现、概率为 0 的 token 从不出现；拒绝采样的参照物是目标分布本身。

**常见误解**：「带 seed 的请求只影响它自己」——只要有一个请求带 seed，整批都从融合采样换到分步采样。另一个：「有结构化输出的请求不能走融合采样」——bitmask 在选择之前就把不允许的 token 写成 −∞，四个排除条件里没有一条和它有关。

原文：[《采样算子——每步按请求选实现》](/sampling-operators.html)。

### 14. 带反向的算子

**核心问题**：把一个只有前向的 RMSNorm 变成能训练的算子，要多交哪几样东西？反向有哪几种写法，各在什么时候选？

**结论**：多交三样。一是反向：给定损失对输出的梯度，算出对 `weight` 和对 `x` 的梯度，以一条求导规则或一个 `backward` 的形式交出。二是为反向保存的张量：`x`、`weight` 和每行的 $$r$$，为了不在反向重算 $$r$$，前向通常多返回它作为第二个输出；保存的是前向那块内存的引用，要一直占到反向，所以算子不能原地改写被保存的张量。三是可重放：打开重计算时这一段前向会被执行两遍，算子的随机数要从可恢复的生成器取，前向不能有只该发生一次的副作用。写法五种：前向能用原语拼出来、保存量和 kernel 数都可接受时，什么都不写；算子要进 PyTorch 主仓库时，写 `derivatives.yaml` 的一条规则；原语版多存了中间结果、或反向 kernel 太多、而编译器又解决不了时，写 `torch.autograd.Function`；前向是外部 kernel、并且要让编译器和导出工具把它当成一个有 schema 的算子时，用 `torch.library.custom_op` 加 `register_autograd`，它只接受函数式的算子；反向的几次读写值得合并时，把后两种的 `backward` 换成一个手写的融合 kernel。

**必记**：

- 在 `x = [1, 2, 3, 4]`、`w = [1, 0.5, 1.7, 1]`、`g = [1, 0, -1, 2]` 上，对 `x` 的梯度是 `[0.317679, -0.094938, -0.763159, 0.540419]`，有限差分给出同样的数。
- autograd 图：前向每调一次可求导的算子建一个节点，`_saved_*` 是保存的张量，反向走过节点后释放。峰值在前向刚结束、反向刚开始的那一刻。
- Llama 3 8B、8192 个 token：一个 [8192, 14336] 的 bf16 张量是 224 MiB；SwiGLU 的原语写法存三个，Megatron-LM 的 SwiGLU 只存输入，再打开 `fp8_input_store` 减半。它没有 bias、装了 Triton 时走 `TritonSwiGLUFunction`，前向、反向各一个 Triton kernel，反向直接读 FP8 副本；没装时退到 `SwiGLUFunction`，由 `torch.compile` 融合。
- 省法四种：只存输入、存低精度（动了反向的数值）、卸载到 CPU（要和计算重叠）、整段重计算（这一段必须能重放）。
- `torch.utils.checkpoint` 默认只恢复 CPU 和当前设备的默认 RNG 状态，只比两遍张量的个数、形状、数据类型和设备；Megatron-LM 为命名的 RNG 状态自己写了 `CheckpointFunction`，Transformer Engine 为 FP8 的 scale 在重算前换回旧值。
- 最小 Triton kernel 的分工与难点：前向一个 program 算一行，留下每行的 `rstd`；反向 `dx` 也按行算，难点是 `dw` 要把所有行加起来，而 program 之间不能互等。原子加、分组加锁的结果随调度变；固定分组两步归约（每个 program 加完固定的一组行写一行部分和，第二步按列相加）逐位可复现，TE 的 `rmsnorm_bwd` 也这样做。两个 kernel 照 custom_op 版接成算子，Fake 实现按累加精度报 `rstd` 的类型。
- 测试分四类：`gradcheck` 查公式，`opcheck` 的 `test_autograd_registration` 查登记，和参考答案比数值，同一个种子下开、关重计算比梯度。
- 换进训练框架：参数的名字、形状和初始化不动，只换 `forward`。torchtitan 用 `@override` 换掉配置，Megatron-LM 用 `--spec` 换掉层里的两个归一化；换完看图上的节点名和保存的字节数，确认换上了。
- 挂上 LoRA：基座冻结后本来不用存输入，A 的梯度又要用它，一层 2048 个 token 多存 16 MiB。

**常见误解**：「`gradcheck` 过了，这个训练算子就对了」——它只查公式；保存量决定显存够不够，可重放决定重计算之后梯度还对不对，这两样出了错程序不会报。

原文：[《带反向的算子》](/operators-with-backward.html)。

### 15. 融合优化器

**核心问题**：优化器的一步，状态存在哪里，怎样进 checkpoint？PyTorch 的 AdamW 有三种实现，它们各把一步变成多少次算子调用、读写多少字节，没有指定时默认用哪种？换成 Muon 这样要做矩阵乘的更新，算子又该怎样写？

**结论**：优化器的状态是每个参数张量一份 `exp_avg`、`exp_avg_sq`（形状、类型、设备都和参数相同）和一个标量 `step`，存在优化器对象的 `self.state[p]` 字典里，第一次 `step()` 时才创建；它经 `optimizer.state_dict()` 进 checkpoint，键是参数的序号，加载时按构造优化器时的参数顺序对回去。丢了不报错：$$m$$、$$v$$ 从 0 重新累积，步数从 1 开始。三种实现：for-loop 对每个参数张量做 9 次运算，N 个张量 9N 次，每个参数读写 80 字节（float32）；foreach 每个（设备，类型）组 9 次 `torch._foreach_*` 算子调用，读写量不变，另有一份和全部参数一样大的临时张量；fused 每组 2 次调用，每个参数读写 28 字节，配合 `GradScaler` 时 32 字节。`fused`、`foreach` 都不指定时不会选 fused：参数在 `cuda`、`xpu`、`mtia` 等设备上时用 foreach，否则（包括 CPU）用 for-loop。Muon 换了瓶颈：AdamW 每个数只看自己，时间花在读写显存，所以要融合成一个 kernel；Muon 把整个梯度矩阵的各个方向拉到差不多强，要做 5 次迭代、每次三次矩阵乘，时间花在运算上，所以要用 bf16 的矩阵乘，把同形状的矩阵叠成一批一次算完。

**必记**：

- Llama 3 8B 有 291 个参数张量、8,030,261,248 个参数；参数、梯度、$$m$$、$$v$$ 四份 float32 共 128 GB，其中优化器状态 64.2 GB。
- `_fused_adamw_` 是张量列表上的原地算子，schema 里 `Tensor(a!)[]` 标出会被写的列表；一次调用在 CUDA 上按块分批成多次 kernel 启动。
- torchtitan 的配置默认 `fused=True`；Megatron-LM 按 `import` 是否成功在 Transformer Engine、Apex、PyTorch 之间回退，退到 PyTorch 时没有传 `fused`，走的是 foreach。
- 自己写一个融合优化器交四样：kernel、标好 `!` 的张量列表 schema、把状态放在 `self.state[p]` 里的 `Optimizer` 子类、和单张量循环版逐步比对的测试。
- 接进 torchtitan：参数是切在多张卡上的 DTensor，用 `register_sharding` 给算子写一条切分规则；优化器继承 `torch.optim.AdamW`，只换 `step`，再用 `pattern` 把参数交给它。AdamW 每个数只看自己，切开来算和合起来算一样，不用通信。
- Muon 只给隐藏层的二维权重用，embedding、输出层和一维参数仍用 AdamW；矩阵切在几张卡上时，至少要把每次迭代的小矩阵跨卡求和。Llama 3 8B 一步的运算下限约 673 ms，同样这些参数融合 AdamW 的读写下限约 58 ms（H100 峰值估算，不是实测）；它和 batch 无关，batch 大时只占百分之几。
- 约束：优化器状态不受重计算和多卡归约牵扯，跟着参数切分；录进 CUDA Graph 时步数必须在 GPU 上、参数组要设 `capturable`；验收必须有「存、读、再走一步」的对照。

**常见误解**：「`torch.optim.AdamW` 在 GPU 上默认就是 fused」——默认是 foreach，fused 必须显式传。另一个：「foreach 减少了读写量」——只减少了算子调用次数，每个参数仍读写 80 字节。还有：「Muon 也写成一个融合 kernel 就快了」——它的时间不在读写上，要靠低精度的矩阵乘和按形状成批。

原文：[《融合优化器》](/fused-optimizer-operators.html)。

### 16. 低精度训练算子：FP8 与 NVFP4

**核心问题**：delayed scaling 的缩放系数，状态存在哪里，怎样进 checkpoint？TE 的另外三种 FP8 recipe（current scaling、按块缩放、MXFP8），scale 各从哪来、粒度多大，换用它们以后哪些约束不再成立，什么时候该选哪一种？FP8 线性层的反向怎样写，写好的 kernel 怎样接进训练框架？降到 4 位（NVFP4）还要多做什么？

**结论**：delayed scaling 的状态是每个 TE 模块的 `scale` 和 `amax_history`（`Linear` 前向 [3] 与 [L, 3]，反向 [2] 与 [L, 2]，L 默认 1024），存在模块的 `fp8_meta` 字典里，同时被 `FP8GlobalStateManager` 的全局缓冲引用；第一次在 FP8 上下文里前向时才按配方创建，所以不能登记成 buffer。它经 `get_extra_state()` 连同配方一起 pickle 成一个 `uint8` 张量，以 `<模块路径>._extra_state` 为键进 `state_dict`；TE v2.22.0 加载时默认拒绝这份 pickle，要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`。另外三种的 scale 都取自这一步：`Float8CurrentScaling` 整个张量一个 FP32 scale，scale = 448 / amax；`Float8BlockScaling` 每块一个，块是 1×128（默认用于激活和梯度）或 128×128（默认用于权重），scale 默认取 2 的整数次幂；`MXFP8BlockScaling` 每 32 个一块，scale 以 E8M0（1 字节，只存指数）保存。三者的状态类里没有张量，于是重计算不用换回状态，`_extra_state` 是空张量，CUDA Graph 下没有要放在回放之外的更新，`torch.compile` 可以用；current 只在序列并行时对要 all-gather 的张量做一次 all-reduce，按块和 MXFP8 不需要同步 scale。代价是 current 每次量化多读一遍输入，1×128、1×32 的块在训练时要从高精度输入量化行、列两份。选择：SM 10.x（数据中心的 Blackwell、Rubin）上用 MXFP8，SM 12.0 及以上用 current（两者都是 TE 在这类 GPU 上的默认）；SM 9.0、CUDA ≥ 12.9 且张量里有量级差很多的部分时用按块；激活有尖峰或要 `torch.compile` 时不选 delayed。反向把「转成 FP8」当作不存在，照普通线性层做两次矩阵乘：前向存下的 FP8 的 x、w 直接用，只新量化梯度；写好的 kernel 注册成算子、用 `register_autograd` 连上反向，再装进模块；只想换掉 TE 的量化一步，写一个 `CustomRecipe`。降到 4 位用 `NVFP4BlockScaling`，同样没有跨步状态，但多做三件事：权重 16×16 一个 scale，梯度随机舍入，算权重梯度前做随机 Hadamard 变换。

**必记**：

- delayed scaling 前向只读 scale、只写历史第 0 行；退出 autocast 时归约 amax、更新 scale、滚动历史。历史里没见过的大数出现那一步被截断，下一步才改正。
- 跨步状态带来三条约束：重计算时第二遍前向要换回第一遍之前的状态（所以要用 Transformer Engine 自己的 `checkpoint`）；多卡时默认把 amax 在组内取最大；CUDA Graph 下状态地址不变、更新放在回放之外。推理侧的 scale 加载时定死，三条都不存在。
- E4M3 在 0.0156 到 448 之间误差都差不多，差 2.9 万倍；小于 0.0156 就很粗，不到约 0.001 变成 0。所以分块只在同一个 scale 管的数差到 2.9 万倍以上时有用：每行比上一行小 10 倍的 8 行里，小 $$10^5$$ 倍的那一行，整个张量一个 scale 时有 44% 的元素变成 0，按块时误差不变；每行有一列 50000 的通道异常值时，其余列的误差 current 6.1%、1×128 5.4%、MXFP8 3.6%，块越短被拖累的数越少。比较时要按行统计、数变成 0 的元素。
- 梯度的格式：整个张量一个 scale 时只能用范围大、但粗一倍的 E5M2（误差 5.4%），分块之后能放心用 E4M3（2.7%）。
- 反向：一层五个量化点，默认量化其中三个（x、w、y 的梯度），前向一次、反向两次矩阵乘，可以共用一个 kernel。1×128、1×32 的块在反向要按列读，一起相加的数必须用同一个 scale，所以要从高精度输入另量化一份。
- NVFP4 的三件事各解决一个问题：权重分方块，前向按行、反向按列读到同一份数；梯度随机舍入，单次更不准，平均起来没有偏差（就近舍入时，格子上的 0.2 累加一万次仍是 0）；随机 Hadamard 变换把一块里的大数摊开，g 和 x 都乘同一个 H，矩阵乘时自己抵消。变换并不减小总误差，只是不让小的数全变成 0。
- NVFP4 不是每层都用：Nemotron 3 Super 把最后 15% 的层、attention 投影、embedding 留在 BF16。它也不一定更快：有报告说 Nemotron 3 Ultra 预训练，NVFP4 比 MXFP8 在 GB300 上慢 2.0%、GB200 上慢 8.3%。
- 自己写量化 kernel：看历史只要一个 kernel，转换时顺带用 `atomic_max` 记下最大值；current 要两个 kernel，先求最大值再转换；MXFP8 一个 program 管 32 个数，读进寄存器后求最大值、定 scale、转换一次做完。
- 硬件：delayed 与 current 要 SM ≥ 8.9；按块要 SM ≥ 9.0 且 CUDA ≥ 12.9；MXFP8 要 SM ≥ 10.0 且 < 12.0；NVFP4 训练要 SM 10.0 或 10.3，从不作默认。不传 recipe 时 SM 10.x 用 MXFP8，SM 12.0 及以上用 current，其余用 delayed；硬件不支持时 `check_recipe_support` 抛 `RuntimeError`，不退回别的 recipe。
- 接入：TE 里换 recipe 就是换传给 `te.autocast` 的对象；Megatron-LM 用 `--fp8-format` 打开 FP8、`--fp8-recipe` 选 recipe（默认 `delayed`），格式总是取 `--fp8-format`；NVFP4 用另一组 `--fp4-format`、`--fp4-recipe`，两组不能同时设。
- 从 delayed scaling 存下的 checkpoint 改用 MXFP8 接着训，加载时仍要设那个环境变量；新 recipe 的量化器不读这份状态。
- 两类训练状态（优化器、delayed scaling）丢了都不报错，验收必须有「存、读、再走一步」的对照。
- FP8 的反向不能用 `gradcheck`：输出是一级一级的，挪一点点要么不变、要么跳一格。改成和 float32 的梯度比、和参考实现比，再开、关重计算比梯度：PyTorch 自带的 `checkpoint` 下，delayed 的梯度差 9.1%，不报错。

**常见误解**：「checkpoint 里少了 FP8 状态，加载会报错」——空的 `_extra_state` 被静默跳过，scale 从 1 开始，第一步里小的数（约 0.0156 以下）变粗甚至变成 0。另一个：「FP8 训练开重计算就得用 TE 的 `checkpoint`」——只有 delayed scaling 需要；current、按块、MXFP8 的 scale 只由这一次的输入定，两遍前向逐位相同。

原文：[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html)。

### 17. 多实现的选择与回退

**核心问题**：一个 W4A16、group size 128 的线性层在 H100 上是怎样选到 kernel 的，候选全都不能做时会发生什么？评判一个选择层看哪些条件？vLLM 的各套机制各满足了几条？

**结论**：构造这一层时，量化方法类把它的形状和量化参数装成一份配置（权重类型 `uint4b8`、bf16 激活、group size 128、无 zero point），`choose_mp_linear_kernel` 沿 CUDA 的七个候选依次检查：类名在 `VLLM_DISABLED_KERNELS` 里的跳过，`is_supported` 不过的跳过，再调 `can_implement(config)`，第一个返回真的被选中。H100 上先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受；权重加载后被重排成 Machete 的布局，之后不能换。全都不能做时，把每个候选的拒绝理由拼成一条消息抛 `ValueError`，不静默回退。评判一个选择层看四个条件：有序的候选，平台给默认值、部署者可以覆盖；实现自己声明能力；表尾有一个必定成功的实现；选择结果可解释、可观测。v0.35.0 里没有一套四条全满足：已弃用的 IR 优先级表满足前三条；低比特线性层和 MoE 的 oracle 有表和能力声明，但部署者只能删候选或指定一个，mixed precision 等几张表没有兜底；attention、线性层、MoE 选中了谁都在 info 级的汇总表里，差在理由：attention 和 MoE 的在 debug 日志里，线性层选成功时丢弃；all-reduce、通信与 GEMM 的重叠和采样有兜底，每次调用选了谁却没有记录；线性注意力与 SSM 的 kernel 有 Triton 兜底，选择写在层的构造函数里；`CustomOp` 和 LoRA 的 wrapper 只有平台到实现的固定映射；FP8 recipe 没有兜底，硬件不支持就报错。

**必记**：

- 一次选择里的五个问题：候选在哪登记、谁判断能不能做、几个都能做时取谁、全都不能做怎么办、怎么知道选了谁。
- 绑的东西给出最早、最晚的界限：候选实现各要一份互不兼容的持久布局的三套（线性层 kernel、attention 后端、MoE 专家实现）最晚在构造或加载时定；绑本步属性的（all-reduce、通信与 GEMM 的重叠、采样与拒绝采样、MoE 的分块参数、LoRA 的编号表）最早到调用时才能定；什么都不绑的（`CustomOp`、vLLM IR）哪个时间点都行；融合 pass 绑图里相邻的算子模式，在编译时定。一项选择只要改写了别的数据，就只能做一次，除非几个实现读的是改写后的同一份。
- 四种容易看错的情形：共用一份持久状态的候选可以分段、分步选（GDN 的 prefill 与 decode kernel）；绑一块常驻缓冲区的部分只定一次（`GemmRsAr` 的 `partial`）；跨步状态让一个「不绑布局」的选择也带上了历史（FP8 的 delayed scaling）；每步变的可以是数据，不是实现（LoRA 的编号表）。
- 看的是候选之间是否共用同一份持久布局，不是算子有没有持久布局：ROCm 上的 `RDNAHybridW4A16LinearKernel` 把 4 bit 权重只存一份，每次调用按激活的行数在 HIP 的 skinny GEMM 和 Triton kernel 之间切换；`TritonOrDeepGemmExperts` 关掉 E8M0 之后每步把同一对 `w1`、`w2` 交给 DeepGEMM 或 Triton。两者都把切换做在一个候选的内部，构造时照常只选一次。
- 附录的三张表共十七项机制（构造或加载时定 6 项、编译期或每步定 8 项、训练侧 3 项），分两次定的 LoRA、线性注意力与 SSM、MoE 各占两项；`PluggableLayer` 换整个层的类，按硬件分开的模型目录换整个模型的实现，它们不选 kernel，单列一张表。
- 执行方式会改写「每步定」：回放 CUDA Graph 时，all-reduce、MoE 的查表、GEMM 重叠的门槛每个捕获尺寸定一次；LoRA 的 grid 大小按 LoRA 档位分图；含 GDN 层的模型只有纯 decode 的 batch 整图回放；token 数不超过 `max_token_num` 的编译范围里，all-reduce 与 RMSNorm 在编译时就换成了融合 kernel；采样和拒绝采样在图外，每步都判断。
- Megatron-LM 的优化器在导入时选定，原因是依赖探测（三级 `try` / `except ImportError`），和绑什么无关；FP8 recipe 在进入 `autocast` 时定，因为 recipe 由调用方随上下文传入。
- 有兜底的都是不绑布局、绑本步属性或候选共用状态的；绑互不兼容持久布局的三套都没有兜底。
- vLLM IR 满足前三条仍被弃用：四个条件评的是选择层做得好不好，不评这里该不该有一层。
- 回退按三个问题走：部署者点名要的，做不了就报错；每次调用都可能发生的，悄悄换、记个数；启动时一次性的，有兜底就换过去并告警，没有就报错并列出理由。
- 自己写选择层：候选返回「不能做的理由」，选择循环里不出现具体的名字，走到兜底就告警。接回 vLLM 时要留意：`register_linear_kernel` 只能追加到表尾，前面的候选能做就轮不到它。
- 整层算子只在结构稳定且收益显著的地方做；原语和复合算子的回退最便宜，原图就是回退。
- 判断一处选择是否越层的三个问题：部署者能不能不改代码换掉它，结果能不能在日志里看到，加新实现要不要改调用方。

**常见误解**：「好的选择层一定要有兜底」——解量化兜底会让 Llama 3 8B 每个 decode 步的权重访存下限变成约 8.8 倍，启动时报错、让部署者换格式或换硬件，比带着这个延迟上线好。另一个：「权重按 kernel 重排过的算子，运行中都换不了实现」——两个 kernel 读同一份布局时可以换，`RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts` 就是这样做的。

原文：[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 18. 算子的运行与排障

**核心问题**：vLLM v0.35.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？线上的一个算子结果不对或者变慢了，按什么顺序查？

**结论**：不开编译时依次经过六站：模型层的 `RMSNorm`（一个 `CustomOp`，构造时在 CUDA 上选定 `forward_cuda`）；`forward_cuda` 里的批不变检查，不开就调 `forward_native`；IR 算子 `ir.ops.rms_norm`；按候选表 `["vllm_c", "native"]` 从前往后问，选出 `vllm_c`；`vllm_c` 分配输出、调用 `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher；最后启动 `csrc/layernorm_kernels.cu` 里的 CUDA kernel。开编译（默认）时，`CustomOp` 被关掉，IR 算子被记成图节点，`VllmIRLoweringPass` 查同一张候选表（这时默认是 `["native"]`）选中 `native`，把节点替换成一串 PyTorch 原语，由 Inductor 融合生成 Triton kernel。排查顺序：起不来先按启动报错的类型定位。在运行的，先确认出问题的算子实际跑的是哪个实现：默认日志里的汇总表列出 attention、线性层、MoE 各选中了谁；没选上的理由和 RMSNorm 的选择要带 `VLLM_LOGGING_LEVEL=DEBUG` 再启动一次；构造时选的读层对象上的属性，每步才选的对照判断条件，最后用时间线核对实际启动的 kernel。确认是谁之后再查数值和性能：数值差在容忍度内的不用修，超出的做隔离实验，从现在的运行方式出发，一次只改一样。

**必记**：

- 同一块 H100 上，两种运行方式默认跑的不是同一个 RMSNorm kernel：不开编译是手写的 CUDA kernel，开编译是 Inductor 生成的 Triton kernel。v0.35.0 给 44 个模型架构默认打开另一种 CUDA Graph 分段方式、把编译模式设成 `NONE`，它们走的是不开编译时的 `custom_ops` 和候选表。
- Llama 3 8B 一步做 65 次 RMSNorm：第一层入口那次不带残差，其余 64 次带残差，用的是另一个 IR 算子 `fused_add_rms_norm`。两个算子各有一张候选表，换实现、做实验都要两张一起改。
- RMSNorm 一次调用上的四个选择点：`CustomOp` 构造时按平台选方法、批不变开关、IR 候选表、PyTorch Dispatcher 按设备。
- 编译器对一个算子有两个相反的要求：看得见原语才能融合，又要一个能整体替换的节点让融合 pass 匹配。
- vLLM 自己的融合 pass 补的是 Inductor 做不到的三类：一边是不透明的手写算子、一边是通信、一边是引擎私有的状态。默认配置下，单卡 bf16 的 Llama 一个融合 pass 都不开。
- 三种融合办法，确认有没有生效的地方各不相同：编译器自动融合看 profiler 里 `triton_` 开头的 kernel；图上按模式替换看 debug 日志里的 `fusion pass matches`，命中编译缓存时没有这条日志；在模型代码里直接调的，看调用点查表查到了什么。
- 不透明算子四项代价：融合断开、多出来的拷贝（忘了登记时）、要写 Fake 实现、换实现要重编。
- 默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切口也是融合的边界。
- 四类症状各修在一层：起不来，修交付或实现的签名；选错或回退，修配置或能力声明；数值超出容忍度，修 kernel；变慢，先看是不是回退、融合没发生或缓存键变了。
- 隔离实验分两套。默认开着编译：先只关 CUDA Graph（`-cc.cudagraph_mode=none`），再关编译，并把 `custom_ops` 写死成 `none`、两张候选表写死成 `native`，否则关编译会顺带换掉实现。本来就是 `--enforce-eager`：没有编译也没有 CUDA Graph，只把两张候选表换成 `native`。
- 一个案例：移植模型时给归一化写了 `dtype=torch.float32`，权重是 fp32、输入是 bf16，`vllm_c` 不接，不开编译时每步从 65 个 kernel 变成 1 × 8 + 64 × 11 = 712 个；开编译时本来就选 `native`，所以不慢。
- 训练侧另有一类「不报错但梯度错」：重计算的两遍不一致，checkpoint 里漏了状态，反向用原子加，反向公式漏了一项。每一步都比同一批数据、同一个种子下的梯度，不比损失曲线。

**常见误解**：「日志里没有跳过记录，说明选中的就是首选实现」——跳过日志只能证明某个实现没接这组参数，不能从没有日志推断选中了谁；最后的依据是 profiler 里实际启动的 kernel。另一个：「数值不对，先切到 `--enforce-eager` 试一下」——它同时改了编译、CUDA Graph 和 RMSNorm 的实现，恢复正常也不知道是哪一样。

原文：[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

## 三、贯穿全系列的几条线

各篇里有五条线反复出现：绑什么决定什么时候定、实现路线与融合办法、每类算子多交什么、拿参考实现当基准的测试、状态。下面每条落成一张表，最后是概念表。

### 1. 绑什么，决定什么时候定

总纲的[分类表](/operator-development-from-kernel-to-engine.html#这些算子为什么不能用同一套办法接)按「绑什么」给各类算子排了时间点。[《多实现的选择与回退》的附录](/multiple-implementations-selection-and-fallback.html#1-按机制查)按什么时候定把各套机制分成三张表；下表的「绑什么」「什么时候定」两列照抄这三张表的十七项机制，再加两列后果，并补上表外的带反向的算子：

| 算子（机制） | 绑什么 | 什么时候定 | 结果存在哪 | 运行中能换吗 | 没被选中的实现占资源吗 | 详见 |
|---|---|---|---|---|---|---|
| RMSNorm、激活、RoPE（`CustomOp`） | 不绑 | 构造层时 | 层对象的 `_forward_method`，一个方法引用 | 原理上能；机制只在构造时选一次 | 不占 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用) |
| RMSNorm、RoPE 等五个算子（vLLM IR 的候选表，已弃用） | 不绑 | 装表在 worker 启动时<br/>选择在编译时；不开编译则每次调用 | `IrOp._priority_impls`，每个算子进程内一份 | 能：不开编译时每次调用都沿表重选 | 不占 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#3-候选表怎样来) |
| 低比特线性层 | 各 kernel 互不兼容的权重布局 | 构造层时选<br/>权重加载后按选中的 kernel 重排 | 层上的 `quant_method.kernel`，和重排过的权重 | 不能：换 kernel 要重排权重<br/>候选内部共用一份权重的可以：`RDNAHybridW4A16LinearKernel` | 不占 | [《低比特线性层》](/low-bit-linear-layer-operators.html#六vllm-怎样选-kernel) |
| LoRA，第一行（选 wrapper） | 平台；不绑 adapter 的数值 | 构造 LoRA 管理器时（`load_lora_model`，基座权重处理完之后），一次 | 交给每个 `*WithLoRA` 层的 wrapper；槽位张量 `[max_loras, …]` 同时分配 | 进程内不换：一个平台只有一种实现 | 不占；槽位按 `max_loras` 常驻，和加载了几个 adapter 无关 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#2-v0350-里的选择点) |
| LoRA，第二行（编号表与分块） | 本步每个 token 挂哪个 adapter<br/>本次调用的 token 数 | 每步：`set_adapter_mapping`，映射或槽位布局变了才 `update_metadata` 重建编号表<br/>每次调用：`get_lora_op_configs` 按 M 是否小于 128 取分块<br/>回放 CUDA Graph 时：grid 第三维按捕获的 LoRA 档位 | wrapper 上预分配的编号表张量，每步原地拷入 | 能：下一步重建编号表 | 不占 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#4-每一步的编号表) |
| attention 后端 | 各后端互不兼容的 KV cache 布局与块大小<br/>每步的元数据 | 构造 attention 层时，结果按配置缓存 | `Attention.attn_backend` 与 `Attention.impl`，和按它的要求分配的 KV cache | 不能：换后端要重新分配 KV cache | 不占 | [《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html#二什么时候选哪种后端) |
| 线性注意力与 SSM，第一行（后端与 prefill kernel） | 层类型（`mamba_type`）：后端随层类一起定<br/>prefill、decode 的各 kernel 读写同一份状态槽位 | 构造层时：`get_mamba_attn_backend` 按 `mamba_type` 取后端；GDN 的 `_resolve_gdn_prefill_backend`、Mamba2 的 `--mamba-backend` 等在层的构造函数里选 kernel | 后端随层类型定，不另存；状态的形状由层的 `get_state_shape` 给出 | 后端不能：随层类型定<br/>prefill kernel 进程内不换 | 不占 | [《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#1-两层选择层类定后端层里再选-kernel) |
| 线性注意力与 SSM，第二行（decode kernel） | 本步 batch 的组成：纯 decode、混合、带草稿 token | 每步：`_forward_core` 把本步分成 decode、prefill 两段，按组成选 decode kernel<br/>纯 decode 的 batch 整图回放时：每个捕获尺寸一次 | 不存；几个 decode kernel 都按槽位原地更新同一份状态 | 能：下一步按新的组成选 | 不占 | [《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#4-decode一个-kernel-做完门控和一步递推) |
| MoE 层，第一次 | 各专家实现互不兼容的专家权重布局<br/>跨卡通信方式 | 构造时选专家实现<br/>权重加载后转换、拼装 | 层上的 `quant_method.moe_kernel`，和转换过的专家权重 | 不能：换专家实现要重新转换权重<br/>候选内部共用一份权重的可以：`TritonOrDeepGemmExperts`（关掉 E8M0 后） | 不占 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现) |
| MoE 层，第二次 | 本步的 token 数 | 每步：专家实现的 `apply` 开头查分块参数<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存 | 能：下一步重新查 | 不占 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#五每步按-token-数定分块参数) |
| all-reduce | 本步消息的大小 | 启动时建候选<br/>每次调用走判断链<br/>回放 CUDA Graph 时：每个捕获尺寸一次 | 不存 | 能：各候选读写同一个普通张量 | 占：每个候选的缓冲区常驻 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选) |
| 通信与 GEMM 的重叠（序列并行） | 本次调用的 token 数<br/>`GemmRsAr` 另绑一块常驻的对称内存 `partial` | 启动时：`maybe_init_gemm_rs_ar` 定能不能用，开关定 RS 或 AR 模式<br/>构造时：每个投影层 `can_run`<br/>每次调用：`should_run` 加模型自己的门槛；all-gather 一侧 `can_sp_all_gather_matmul` | 进程级的 `GemmRsAr` 对象，不能用时模型拿到 `None`；每次调用的选择不存 | 每次调用能：两条路输出同一段 token 的结果<br/>RS 与 AR 模式进程内不换：`partial` 只建一份 | 占：`partial` 按 `max_num_batched_tokens` 常驻 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#2-方案二一个-kernel-里边算边加vllm-的-gemmrsar) |
| 采样 | 本步这一批请求的采样参数<br/>这一步有没有草稿 token | 启动时探测<br/>每步：有草稿 token 整批走 `RejectionSampler`，否则 `Sampler` 再判断融合或分步 | 不存 | 能：几条路读同一份 logits | 几乎不占 | [《采样算子——每步按请求选实现》](/sampling-operators.html#4-每步怎样选中它) |
| 编译期的融合 pass | 图里相邻的算子模式 | 编译时，每个 token 数范围一次 | 编译出的图，进编译缓存 | 不换：改了开关，缓存失效后重新编译 | 不占 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#五vllm-自己的融合-pass) |
| 优化器实现（PyTorch） | 不绑：三种实现读写同一份状态 | 构造优化器时传参<br/>都没传时每次 `step` 判断，结果不变 | `param_groups` 里每组的 `foreach`、`fused` | 原理上能：状态不用转换 | 不占 | [《融合优化器》](/fused-optimizer-operators.html#3-没有指定时默认用哪种) |
| 优化器实现（Megatron-LM） | 不绑；按环境里装了哪些库探测 | 导入 `megatron.core.optimizer` 时 | 模块里 `Adam` 这个名字指向的类 | 进程内不换：导入只执行一次 | 不占 | [《融合优化器》](/fused-optimizer-operators.html#2-megatron-lm按导入是否成功在三个库之间回退) |
| FP8 训练的 recipe（Transformer Engine） | delayed scaling 绑跨步状态：每个模块的 scale 与 amax 历史<br/>其余几种不绑：scale 取自这一步 | 进入 `te.autocast` 时：用传入的 recipe，不传时 `get_default_fp8_recipe` 按算力选<br/>Megatron-LM：`--fp8-recipe` 经 `get_fp8_recipe`、`--fp4-recipe` 经 `get_fp4_recipe` 构造 | 模块的 `fp8_meta["recipe"]`；delayed scaling 另在 `fp8_meta` 里建状态，经 `_extra_state` 进 checkpoint | 能：换传给 `autocast` 的对象，模块不用改<br/>delayed scaling 的状态换走后用不上 | 不占 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#1-te换传给-autocast-的对象) |
| 带反向的算子（三张表之外） | autograd 图里为反向保存的张量 | 每次前向时建图 | 图上的节点，一次反向后释放 | 换实现会改变保存量 | 不占 | [《带反向的算子》](/operators-with-backward.html#六现有的几种写法) |

Table: 各类算子绑什么、什么时候定，以及定了之后的后果

**说明**：

- 「运行中能换吗」一列为「不能」的三行，正是选择之后改写了别的数据的三行：重排过的权重、按后端要求分配的 KV cache、转换过的专家权重。决定它们的是候选之间是否共用同一份持久布局：`RDNAHybridW4A16LinearKernel` 和 `TritonOrDeepGemmExperts` 内部的两个实现读同一份权重，所以能在运行中切换，后者要先关掉默认打开的 E8M0（[「绑了什么，决定什么时候能定」](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定)）；
- 线性注意力与 SSM 是「共用一份持久状态」的例子：递推状态每步原地覆盖，prefill 和 decode 的 kernel 读写同一个槽位，所以 prefill 的 kernel 构造时定、decode 的每步按 batch 的组成换。H100 上 Qwen3-Next 的 GDN 层 prefill 用 FlashInfer、decode 用 FLA 的 packed decode，两个库的 kernel 接力读写同一个槽位；
- LoRA 每步变的是数据，不是实现：一个平台只有一种 kernel，构造时定；每步重建的是「每个 token 用哪个槽位」的编号表，换 adapter 只是把 A、B 拷进启动时就分配好的槽位。这些选择都不需要 adapter 的数值，所以槽位能在加载任何 adapter 之前分配；
- 同时绑两样的拆成两次定：MoE、LoRA、线性注意力与 SSM 各在构造时定一半、每步定另一半；`GemmRsAr` 绑常驻缓冲区的模式启动时定、用不用每次调用定；
- 执行方式会改写「每步定」：回放 CUDA Graph 时图内的 all-reduce、MoE 查表、GEMM 重叠的门槛变成每个捕获尺寸定一次，LoRA 的 grid 按 LoRA 档位分图，含 GDN 层的模型只有纯 decode 的 batch 整图回放；开编译时 all-reduce 与 RMSNorm 的融合按 token 数范围在编译时定；采样在图外仍每步判断（[「CUDA Graph 和编译会改变时间」](/multiple-implementations-selection-and-fallback.html#4-cuda-graph-和编译会改变时间)）；
- Megatron-LM 和 FP8 recipe 两行的时间点不是由「绑什么」决定的：Megatron-LM 定在导入时，是因为选法是探测依赖库；FP8 recipe 定在进入 `autocast` 时，是因为 recipe 由调用方随上下文传入；
- 候选在哪登记、谁声明能力、部署者怎样覆盖、选不到时怎样、结果怎样观测，逐机制的比较在[《多实现的选择与回退》的第四章](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足四条)。

### 2. 实现路线与融合办法在各类算子上的样子

[《算子的实现路线》](/operator-implementation-routes.html#二三条实现路线)用「加残差、RMSNorm、量化」三步讲清了三条实现路线（原语组合、直接手写、调外部库）和三种融合办法（编译器自动融合、图上按模式替换、在模型代码里直接调融合算子）。后面每一篇的「现有几种实现」都能这样归类，表里前三列是实现路线，后两列是要开编译才有的两种融合办法。第三种「在模型代码里直接调融合算子」用的还是手写或库里的 kernel，归在前面的列里，不另列：

| 算子 | 原语组合 | 直接手写 | 调外部库 | 编译器自动融合 | 图上按模式替换 |
|---|---|---|---|---|---|
| RMSNorm（加残差、量化） | `native`：参考实现的一串原语 | `vllm_c` 的 `_C.rms_norm` | ROCm 上的 AITER<br/>Blackwell 上的 Oink 插件<br/>Blackwell 上 FlashInfer 的 `add_rmsnorm_fp4quant` | 开编译时的默认：Inductor 生成 Triton | `RMSNormQuantFusionPass` 换成融合 kernel |
| 低比特线性层 | 四种新格式的模拟实现：解量化成 bf16 再做普通矩阵乘 | Marlin、Machete、ExLlama、CUTLASS scaled_mm（`csrc/quantization/`）<br/>Triton W4A16<br/>CPU WNA16 | PyTorch 的 `torch._scaled_mm`<br/>FlashInfer、DeepGEMM、Conch、Humming、AITER | 无 | 无 |
| LoRA 线性层 | CPU 的 `sgmv_*`、`bgmv_*`：展开成每行再 `einsum`<br/>测试里逐 adapter 的矩阵乘循环 | Triton 的 `lora_shrink`、`lora_expand`<br/>MoE 上的 `fused_moe_lora` | XPU 的 `vllm_xpu_kernels` 里的 BGMV<br/>FlashInfer TRT-LLM 的 LoRA 专家 | 无 | 无 |
| attention | 测试里连续历史上的参考实现 | `TRITON_ATTN`：读写都用 Triton 写 | `FLASH_ATTN`<br/>`FLASHINFER`<br/>`ROCM_AITER_FA`<br/>`FLEX_ATTENTION`：PyTorch 自带的 `flex_attention` 加掩码 | 无 | RoPE + KV 写入、attention + 量化的融合 pass（默认切图方式下做不了） |
| 线性注意力与 SSM | 测试里的逐 token 递推 | 改写自 FLA 的分块 GDN、Mamba2 SSD、`selective_state_update`、`causal_conv1d`（Triton）<br/>CuTe DSL 的 GDN prefill<br/>CPU 的 C++ 实现 | FlashInfer 的 GDN prefill 与 SSD<br/>AITER FlyDSL | 无 | 无 |
| MoE 专家计算 | 测试里逐专家循环的 `torch_experts` | Triton 的 `fused_moe_kernel`<br/>vLLM 的 CUTLASS 分组矩阵乘<br/>Marlin | DeepGEMM<br/>FlashInfer TRT-LLM<br/>AITER | 无 | 无 |
| all-reduce | 无 | vLLM custom all-reduce | NCCL（pynccl）<br/>PyTorch 对称内存<br/>FlashInfer<br/>AITER | 无 | 开编译时 all-reduce + RMSNorm 换成 FlashInfer 的融合 kernel |
| 通信与 GEMM 的重叠 | 无 | vLLM 的 `GemmRsAr`（CuTe DSL） | PyTorch 的 `fused_all_gather_matmul`、`fused_matmul_reduce_scatter`（torchtitan 的 async TP 直接调它们）<br/>Transformer Engine 的 userbuffers | 无 | Inductor 的 `micro_pipeline_tp_pass` 把「all-gather → mm」「mm → reduce-scatter」改写成对称内存算子 |
| 采样 | 无 | Triton 过滤 + Gumbel kernel<br/>拒绝采样的四个 Triton kernel<br/>CPU 的采样 kernel | `flashinfer_sample` | 无 | 无 |
| 带反向的算子 | 什么都不写，原语自动求导 | `torch.autograd.Function` 或 `custom_op`，再套前向反向各一个融合 kernel | Transformer Engine 的 `nvte_rmsnorm_fwd`、`nvte_rmsnorm_bwd` | 开 `torch.compile`，前向反向一起被融合 | 无 |
| AdamW | for-loop、foreach | PyTorch 的 `_fused_adamw_` | Transformer Engine 的 `FusedAdam`、Apex | 无 | 无 |
| Muon | PyTorch、torchtitan、Megatron-LM 都用现成的矩阵乘拼成 | 无 | 无 | 无 | 无 |
| FP8 训练的量化 | Transformer Engine 测试里 `references/` 下的纯 PyTorch 参考 | 无 | Transformer Engine 四种 recipe 的量化器与 FP8 矩阵乘 | 无 | 无 |

Table: 实现路线与融合办法在各类算子上的对应（「无」表示各篇没有讲到这种做法）

**说明**：

- 各篇自己写的最小 Triton kernel 都属于「直接手写」，每个只抓这一类算子在 GPU 上的一个难点：低比特线性层是 K 循环里边读边解包，LoRA 是行数每步都变的分组取行，attention 是按 `block_table` 逐页读加 online softmax，线性注意力的 prefill 是块内解方程组、decode 是按槽位读写一块状态，带反向的算子是 `dw` 的跨行归约，FP8 线性层是三次矩阵乘共用一个 kernel；内层的分块和 `tl.dot` 指向《GPU Kernel 工程》系列；
- 「编译器自动融合」一列只在两行有内容：编译器能从原语融合出来的是逐元素和规约这类带宽受限的小算子；矩阵乘、attention、MoE 专家计算、递推扫描贴着硬件代际，靠手写和外部库；
- 「原语组合」一列在大多数行都以某种形式存在，哪怕只在测试里：它是语义和对拍的基准。attention 和 MoE 在运行时没有原语写的兜底，所以这两类选不到实现时只能报错；线性注意力与 SSM 的兜底是 Triton 写的通用实现，不是原语；
- 「图上按模式替换」只出现在算子的边界上：RMSNorm 和量化之间、all-reduce 和 RMSNorm 之间、RoPE 和 KV 写入之间、集合通信和相邻的 GEMM 之间。它补的是不透明调用打断的融合。vLLM v0.35.0 没有把 all-reduce 改写成 reduce-scatter、all-gather 的 pass，序列并行由模型代码自己写。

### 3. 每类算子在 RMSNorm 的基础上多交什么

[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#八别的算子多交什么)列了一张「多交什么」的表。后面各篇把每一行兑现成具体的接口：

| 算子 | 绑什么 | 在 RMSNorm 的基础上多交的 | 兑现成的接口 | 详见 |
|---|---|---|---|---|
| 低比特线性层 | 权重的内存布局 | 读懂权重格式<br/>加载后重排权重<br/>声明能处理哪些格式和位宽 | 量化方法类把 checkpoint 归一成约定的布局<br/>`process_weights_after_loading`<br/>`is_supported`、`can_implement` | [《低比特线性层》](/low-bit-linear-layer-operators.html#七把自己的-kernel-接进-vllm) |
| LoRA 线性层 | 每个请求各自的 adapter | 槽位里的权重布局<br/>每步的「行 → 槽位」编号表<br/>按编号表取权重的 kernel | `create_lora_weights`、`set_lora`<br/>`update_metadata` 与 `LoRAKernelMeta.prepare_tensors`<br/>`PunicaWrapperBase` 子类与平台类的 `get_punica_wrapper()` | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#6-加一种-lora-kernel) |
| attention 后端 | 跨步存在的 KV cache | KV cache 的形状<br/>每步的写入和读取<br/>每步的元数据<br/>CUDA Graph 下哪些东西不能变 | `customize_spec`、`supported_kv_cache_layouts`<br/>`do_kv_cache_update`、`forward`<br/>`AttentionMetadataBuilder.build`<br/>`_cudagraph_support` | [《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html#三一个后端的三个类) |
| 线性注意力与 SSM | 定长、每步原地改写的递推状态 | 状态的形状与类型<br/>prefill、decode 两套 kernel<br/>每步的元数据<br/>回到过去要用的快照或重放 | `MambaBase` 的 `get_state_shape`、`get_state_dtype`、`mamba_type`<br/>注册成算子，加进 `CompilationConfig._attention_ops`<br/>builder 的 `build`<br/>`IsHybrid` 与三个取状态的类方法、`get_cache_checkpoint_alignment` | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#5-加一种新的这类层要实现什么) |
| MoE 层 | 专家权重布局、跨卡通信、本步 token 数 | 各段的接口<br/>各段怎样拼装<br/>按 GPU 型号调好的分块参数 | 六个能力声明加 `workspace_shapes`、`finalize_weight_and_reduce_impl`、`apply`<br/>激活格式与 `make_moe_kernel`<br/>`configs/` 下的调优 JSON 与默认配置 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#七接进-vllm加一种专家实现) |
| all-reduce | 本步消息的大小 | 每个实现一个「这个输入我接不接」的判断 | 启动时的 `disabled` 与每次调用的 `should_*` | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#七把一种新的-all-reduce-接进-vllm) |
| 通信与 GEMM 的重叠 | 本次调用的 token 数、一块常驻的对称内存 | 启动、构造、每次调用三处判断<br/>常驻缓冲区<br/>运行时编译的 kernel 要预热 | `maybe_init_xxx`、`can_run`、`should_run`、`apply`<br/>`kernel_warmup.py` 里加上预热<br/>模型代码里二选一 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel) |
| 采样 | 本步这一批请求的采样参数、有没有草稿 token | 融合 kernel 的可用性探测<br/>整批的排除条件<br/>−∞ 的 token 一次都抽不到 | `xxx_sampler_supported`<br/>`fused_sampler_eligible`<br/>`Sampler.__init__`、`sample`、`_sample_random` 与预热四处 | [《采样算子——每步按请求选实现》](/sampling-operators.html#六把一种新的采样-kernel-接进-vllm) |
| 带反向的算子 | 为反向保存的张量 | 反向怎么算<br/>保存哪些张量<br/>重计算时能否原样重放 | 求导规则或 `backward`<br/>`save_for_backward` 或 `setup_context`，前向多返回 $$r$$<br/>随机数从可恢复的生成器取<br/>换进框架：`@override`、`--spec` | [《带反向的算子》](/operators-with-backward.html#十接进训练框架) |
| 融合优化器 | 跨步的状态 | 状态存在哪里<br/>怎样进 checkpoint<br/>张量列表上的原地 schema<br/>多卡时的切分规则 | `self.state[p]` 与 `state_dict()`<br/>`Tensor(a!)[]`<br/>`register_sharding` | [《融合优化器》](/fused-optimizer-operators.html#九优化器的状态) |
| FP8 训练的线性层 | delayed scaling：跨步的 scale 与 amax 历史；其余 recipe 不绑 | scale 从哪来<br/>状态的四个问题（delayed）<br/>行、列两份布局（按块、MXFP8、NVFP4）<br/>反向的两次矩阵乘<br/>NVFP4：梯度的随机舍入、算权重梯度前的变换 | `fp8_meta` 与 `get_extra_state()`<br/>重计算前换回旧状态<br/>recipe 对象传给 `te.autocast`，只换量化 kernel 用 `CustomRecipe` | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#十一接进训练框架) |

Table: 各类算子多交的东西与兑现成的接口

**说明**：表里每一行，「绑什么」决定了「多交什么」。RMSNorm 交的六样（契约、实现、选择、与编译器的接口、测试、交付）每一行都还要交，表里列的是在此之上多出来的。

### 4. 参考实现当基准的测试

每一篇的「测试与验收」都是同一个做法：拿一份慢而简单的实现当基准，被测实现按容忍度和它比，再单独确认运行时真的选中了它。

| 算子 | 和谁比 | 容忍度 | 这类算子特有的测试 | 怎样确认选中了谁 |
|---|---|---|---|---|
| RMSNorm | 原语写的参考实现 `native` | bf16：atol = 1e-3、rtol = 1.6e-2 | 经过选择与直接调用逐位相同<br/>`opcheck` | 实例的 `_forward_method`<br/>`ir.ops.rms_norm.get_priority()` |
| 低比特线性层 | 重排：Python 写的参考重排<br/>矩阵乘：激活 × 解量化后的权重 | 重排逐元素相等<br/>矩阵乘较宽，各测试不同（Marlin 的相对误差小于 0.04） | 重排单独测<br/>选择测试断言类名 | 默认日志的汇总表<br/>每层的 `quant_method.kernel` |
| LoRA | 逐 adapter 的矩阵乘循环 | kernel：bf16 rtol = atol = 6e-2<br/>层：bf16 rtol = 3e-2、atol = 2e-2<br/>批不变：逐位相等 | 「不挂」的行和基座一致<br/>rank、片数、adapter 数扫一遍 | 启动日志 `Using PunicaWrapperGPU.`<br/>层对象的类名 |
| attention 后端 | 连续历史上的参考实现 | 默认 atol = rtol = 1e-2 | 写入 kernel 单独测，逐元素相等<br/>块号打乱<br/>选择测试 | 默认日志的汇总表<br/>打印模型看 `backend=` |
| 线性注意力与 SSM | 逐 token 递推 | 单步对参考：bf16 rtol = 1e-2、atol = 5e-2<br/>GDN 分块对逐步：rtol = 6e-2、atol = 1e-1<br/>中途导出的检查点：逐位相等 | 单步同时比输出和写回的状态<br/>prefill 接 decode 与一口气算完一致<br/>开、关 prefix caching 输出相同 | 启动日志 `Using %s GDN prefill kernel …`、`Using %s Mamba SSU backend.` |
| MoE 层 | 逐专家循环的 `torch_experts` | bf16、FP8、INT8：atol = rtol = 3e-2 | prepare/finalize 与专家类两两配对的组合测试 | 默认日志的汇总表<br/>每层的 `quant_method.moe_kernel` |
| all-reduce | 直接相加 | 不量化的实现逐位相等（rtol = 0、atol = 0） | CUDA Graph 内外各测一遍<br/>`should_*` 作为纯函数单独测边界 | 启动日志只列可用的候选<br/>某一次走了谁要拿消息大小对判断链 |
| GEMM + reduce-scatter 融合 | `torch.mm` 加 `dist.reduce_scatter_single` | rtol = 5e-2、atol = 4.0 | 正好等于门槛的 token 数<br/>补齐的行是 0 | 启动日志 `GEMM-RS is enabled.` 或 `GEMM-RS is disabled because …` |
| 采样 | 过滤：各实现互相比<br/>抽样、拒绝采样：理论分布 | 确定的部分逐位比<br/>随机的部分做分布检验 | 同一个（seed，位置）可复现<br/>概率为 0 的 token 从不出现 | 启动日志<br/>看这一批有没有触发排除条件、有没有草稿 token |
| 带反向的算子 | 有限差分（`gradcheck`）<br/>反向 kernel 另和原语版比 | 在 float64 下比解析梯度与有限差分 | `opcheck` 查登记<br/>开、关重计算比梯度 | 图上反向节点的名字<br/>保存的字节数 |
| 优化器 | 单张量循环版，逐步比参数和状态 | float64 下逐步一致 | 存、读、再走一步<br/>只恢复参数时应当不一致<br/>没有梯度的一步、溢出的一步 | profiler 的 `Optimizer.step#…` 区间里的算子 |
| FP8，delayed scaling | 手算的 amax 序列 | 逐步比 scale 和历史的每一行 | 存、读、再走一步<br/>开、关重计算比梯度 | 模块的 `fp8_meta["recipe"]`<br/>scale 是否离开初值 1 |
| FP8，current、按块、MXFP8 | 同样的块、同样的 scale 规则写的参考实现 | 量化后的值逐位相同 | `_extra_state` 是空张量<br/>行、列两份布局各自从高精度输入量化 | 量化后张量的类型：`Float8Tensor`、`Float8BlockwiseQTensor`、`MXFP8Tensor` |
| FP8 线性层的反向 | float32 算的梯度，和同样 FP8 数据的参考实现 | 和 float32 比，误差与格式的精度相称（E5M2 约 6%）<br/>和参考实现比只差舍入 | 不用 `gradcheck`<br/>开、关重计算比梯度 | `CustomRecipe` 的量化器数调用次数 |

Table: 各类算子的参考实现、容忍度与特有的测试

**说明**：

- 容忍度随算子变宽：RMSNorm 只有一次规约，矩阵乘是几千项的累加，MoE 层串了两次矩阵乘和一次激活，GDN 的分块与逐步两条路径舍入顺序不同。容忍度宽意味着查不出小错，所以能精确比的部分（权重重排、KV 写入、过滤、SSM 中途导出的检查点、FP8 量化后的值）都单独拿出来用逐位相等测；
- 带状态的算子只比输出不够：SSM 的状态写错了，本步输出可能还对，下一步才错；优化器和 delayed scaling 的状态丢了不报错，要「存、读、再走一步」；
- 「测试过了」和「线上用的是它」是两件事。构造时选的读层对象，每步才选的对照判断条件，最后的依据是 profiler 里实际启动的 kernel。汇总表只收 attention、线性层、MoE 三类，RMSNorm 和每步才选的不在里面。

### 5. 状态：从无状态到跨迭代的状态

把各篇里出现的状态按存活时间排开：

| 状态 | 出现在哪类算子 | 多大 | 活多久 | 进 checkpoint 吗 | 给算子带来的约束 |
|---|---|---|---|---|---|
| 没有 | RMSNorm、激活 | 0 | | | 输出只由这一次的输入决定，换实现不用动别的东西 |
| 这一步的 scale | FP8 的 current、按块、MXFP8 | 按块每 128 个（或 128 × 128）一个 FP32；MXFP8 每 32 个一个 1 字节的 E8M0 | 一次量化 | 不进：`_extra_state` 是空张量 | 没有跨步约束；1×128、1×32 的块要从高精度输入量化行、列两份 |
| LoRA 的编号表 | LoRA 线性层 | 每个 token 一个槽位号，按 `max_num_batched_tokens` 预分配 | 一步，映射或槽位布局变了才重建 | 不进 | 每步原地拷入，地址不变；判断要放在主机张量上 |
| 为反向保存的张量 | 带反向的算子 | SwiGLU 原语写法每层 672 MiB，32 层 21 GiB（Llama 3 8B，8192 个 token） | 从前向到本步反向 | 不进 | 不能原地改写；决定存哪些、什么格式、放在哪；可重放 |
| 每请求的 seed | 采样 | 一个 64 位整数 | 到请求结束 | 不进 | 噪声由（seed，位置，token 编号）算出，不存发生器 |
| KV cache | attention 后端 | Llama 3 8B 一个块在一层里占 256 KiB，随并发请求数和上下文长度涨 | 到请求结束（或被前缀缓存留用），不跨进程 | 不进，丢了从头重算 | 布局启动时定；每步变的只是传入的索引；CUDA Graph 下原地改写 |
| 递推状态（conv_state、ssm_state） | 线性注意力与 SSM | Qwen3-Next 一个 GDN 层一个请求约 1.05 MiB，36 层 37.7 MiB，与上下文长度无关 | 到请求结束（快照可被前缀缓存留用），不跨进程 | 不进 | 每步原地覆盖，回不到过去：prefix caching 在块边界存快照，投机解码每个草稿 token 一个槽位，ReplaySSM 从检查点重放；页大小要和 attention 对齐 |
| 重排过的权重 | 低比特线性层、MoE 专家 | `qkv_proj` 的 4 bit 权重约 12.6 MB | 进程的生命周期 | checkpoint 里是量化方法的布局，重排在加载后做 | 实现只能选一次，在重排之前 |
| LoRA 的槽位 | LoRA 线性层 | Llama 3 8B、rank 16：每个槽位 80 MiB，`max_loras` = 8 时 640 MiB | 进程的生命周期；adapter 在槽位里待到被 LRU 换出 | 不进：adapter 从磁盘文件读入 | 启动时按 `max_loras × max_lora_rank` 分配，和加载了几个 adapter 无关；一批的 adapter 数不超过 `max_loras` |
| 候选的缓冲区 | all-reduce、GEMM + reduce-scatter 融合 | custom all-reduce 的数据缓冲区 16 MiB，PyTorch 对称内存 32 MiB（H100、TP = 4，每个 rank）；`GemmRsAr` 的 `partial` 是 `[max_M, N]` 的 bf16 | 进程的生命周期 | 不进 | 所有候选常驻，启动时探测 |
| 优化器的 $$m$$、$$v$$、步数 | 优化器 | 参数的两倍，Llama 3 8B 是 64.2 GB | 整个训练任务，跨进程重启 | `optimizer.state_dict()` | 访存量与 checkpoint 体积；丢了不报错 |
| FP8 的 scale 与 amax 历史 | Transformer Engine 的线性层，delayed scaling | 每个模块约 20 KiB（L = 1024） | 整个训练任务，跨进程重启 | `get_extra_state()` | 重计算、多卡归约、CUDA Graph 三条约束；丢了不报错 |

Table: 各篇里出现的状态，按存活时间由短到长排

**说明**：

- 推理侧的状态要么加载时定死（权重布局、LoRA 槽位），要么是可以重算出来的缓存（KV cache、递推状态）；训练侧的优化器状态和 delayed scaling 的状态是算不回来的历史，所以要进 checkpoint，验收必须有「存、读、再走一步」的对照；
- 同样是到请求结束的缓存，KV cache 追加写、随序列增长，前缀缓存直接引用前面的块；递推状态定长、覆盖写，要回到过去只能提前另存一份，或者从检查点重放；
- 状态越小不等于约束越少：64.2 GB 的优化器状态只牵扯访存和 checkpoint 体积，每个模块约 20 KiB 的 FP8 状态由前向里的算子顺带更新，于是被重计算、多卡、图捕获逐一牵扯。换成 scale 取自这一步的 recipe，这些约束一起消失，代价换成每块存 scale 和两份布局。

### 6. 概念表

| 概念 | 一句话 | 详见 |
|---|---|---|
| 实现路线与融合办法 | kernel 从哪来：原语组合、直接手写、调外部库；怎样和前后的算子融合：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子 | [《算子的实现路线》](/operator-implementation-routes.html#二三条实现路线) |
| Python 入口 | 手写的 kernel 让 Python 调到的三种办法：注册成 PyTorch 算子、直接调 Triton 这类 Python 函数、import 外部库的包 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#二python-怎样调到一个-kernel) |
| 融合、不透明 | 相邻几步放进一个 kernel，中间结果不写回显存；编译器只知道形状、看不到里面算什么 | [《算子的实现路线》](/operator-implementation-routes.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#六手写-kernel-在编译里的代价) |
| 契约 | 公式加容忍度：与基准的差不超过 atol + rtol × 基准值 | [《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#4-什么样的输出算对atol-与-rtol) |
| 参考实现 | 只用 PyTorch 原语写的那一份：语义、对拍基准、兜底 | [《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#四最小实现用-pytorch-原语写的参考实现) |
| schema、DispatchKey、Fake 实现 | 参数和哪些会被改写；按设备挂实现的键；编译时只推形状的实现 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子) |
| `CustomOp` | vLLM 放在模型层和 PyTorch 算子之间、按平台分方法的一层，构造时选一个方法 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用) |
| 权重布局、重排 | 权重在显存里怎么排是实现的一部分；`process_weights_after_loading` 把 checkpoint 排成 kernel 要的布局 | [《低比特线性层》](/low-bit-linear-layer-operators.html#四现有实现的做法) |
| 候选表 | 按格式分、按平台列、按性能排的 kernel 类列表，从前往后取第一个能用的 | [《低比特线性层》](/low-bit-linear-layer-operators.html#3-候选表与排序的依据) |
| 访存受限、算力受限 | 一次矩阵乘的时间不低于「字节 ÷ 带宽」和「FLOPs ÷ 峰值算力」中大的那个；decode 小 batch 在前者，prefill 大 batch 在后者 | [《低比特线性层》](/low-bit-linear-layer-operators.html#1-这一步受访存限制还是受算力限制) |
| 槽位（LoRA） | 启动时按 `max_loras × max_lora_rank` 分配的 A、B 堆叠张量，adapter 用到时拷进空槽位 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#3-槽位布局权重怎样堆成-max_loras-) |
| SGMV、BGMV | Punica 的两种多 adapter 矩阵乘：按连续段各乘一次；每行按自己的槽位号取权重 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#2-punica-的-sgmv-与-bgmv) |
| shrink、expand | LoRA 支路的两步：$$xA$$ 把输入维压到 rank，$$(xA)B$$ 展回输出维；vLLM 分成两个 Triton kernel 启动 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#5-shrink-与-expand为什么分开各怎样分块) |
| 编号表（LoRA） | 每步把每个 token 的 adapter id 翻成槽位号、稳定排序、计数，kernel 照表按组取行 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#4-每一步的编号表) |
| attention 后端 | 声明、每步的元数据、写与读三个类，和 KV cache 的布局一起交 | [《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html#三一个后端的三个类) |
| `block_table`、`slot_mapping` | 请求的第几块是哪个物理块；本步每个 token 写到哪个 slot | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#4-blockblock_sizeblock_tableslot_mapping) |
| `k_scale`、`v_scale` | FP8 KV cache 的按张量 scale，来自 checkpoint，没有就取 1.0 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#七fp8-与-nvfp4-kv-cache) |
| conv_state、ssm_state | 线性注意力层每个请求的两份定长状态：短卷积最近的 3 个输入；每个 head 一个递推状态矩阵 | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#1-一个请求的状态有多少字节) |
| 按块扫描（chunked scan） | 块内用矩阵乘，块间只串行传一个状态；prefill 用它，decode 用单步更新 | [《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#5-同一个结果的三种算法) |
| 块内的方程组，u 与 w | 块内每个 token 的写入量连成一个下三角方程组，一次解出；拆掉起点状态后，沿块串行的只剩 $$U = u - wS$$ | [《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#2-一块之内解一个方程组) |
| 状态快照 | 覆盖写的递推状态在块边界另存一份，供 prefix caching 命中后接着算 | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#1-prefix-caching按块边界留状态快照) |
| ReplaySSM | 只记每步写进状态的量，用时从检查点重放 | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#3-replayssm输入环形缓冲加低频检查点) |
| MoE 的四段与激活格式 | 路由、prepare、专家计算、finalize；专家段与 prepare/finalize 靠激活格式对上 | [《MoE 层（上）——算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html#四vllm-把一层分成四段) |
| oracle、调优配置 | 构造时按量化格式选专家实现；每步按 token 数查分块参数 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#三构造时怎样选出专家实现) |
| E8M0（MoE） | scale 只存 2 的幂；默认打开，`TritonOrDeepGemmExperts` 因此固定用 DeepGEMM，关掉才每步在两个实现之间选 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#5-其他每步才定的事) |
| 共享专家的重叠 | 共享专家不依赖路由结果，在跨卡合并发出之后、等它完成之前算 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#六共享专家和跨卡合并怎样重叠) |
| `should_*` | 候选自己回答「这个输入我接不接」，只读元信息 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#2-每次调用逐个问第一个答应的就用) |
| 序列并行 | 行并行层之后做 reduce-scatter、列并行层之前做 all-gather，中间逐 token 的运算每卡只做 1/n | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#2-停在中间的好处一重复的活只做一份) |
| reduce-scatter、all-gather 与 GEMM 的重叠 | 拆开后每块数据只有一个去向，GEMM 按同样的边界分块，算完一块传一块 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#3-好处二能和矩阵乘同时做) |
| 融合采样、分步采样 | 一个 kernel 做完过滤和抽样；过滤加 Gumbel kernel，噪声可按请求复现 | [《采样算子——每步按请求选实现》](/sampling-operators.html#五每步怎样选实现) |
| bitmask | 结构化输出每个 int32 管 32 个 token，语法不允许的写成 −∞，在采样选择之前做完 | [《采样算子——每步按请求选实现》](/sampling-operators.html#1-bitmask语法允许哪些词) |
| 拒绝采样 | 投机解码的验证：按 min(1, p/q) 接受草稿，被拒的位置从 (p − q)+ 重采样，输出分布等于目标分布 | [《采样算子——每步按请求选实现》](/sampling-operators.html#八投机解码的验证) |
| 保存的张量 | autograd 节点对前向那块内存的引用加版本号，占到反向 | [《带反向的算子》](/operators-with-backward.html#七为反向保存的张量) |
| 重计算、可重放 | 前向不存、反向时把这一段重跑；要求两遍给出同样的结果 | [《带反向的算子》](/operators-with-backward.html#八重计算不存用时再算) |
| 跨步状态 | 这一步算出来、下一步还要用的东西：优化器的矩、delayed scaling 的 scale 与 amax 历史 | [《融合优化器》](/fused-optimizer-operators.html#二adamw-的一步算什么)、[《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#十二有状态的算子怎样验收) |
| 切分规则 | 告诉 DTensor 一个算子的参数可以怎样切；`register_sharding` 登记 | [《融合优化器》](/fused-optimizer-operators.html#2-用-register_sharding-写一条切分规则) |
| Muon | 把梯度矩阵各方向的强度拉到 1 附近的更新，每步 5 次迭代、每次三次矩阵乘 | [《融合优化器》](/fused-optimizer-operators.html#十一muon更新要做矩阵乘的优化器) |
| delayed scaling | 用历史的 amax 定这一步的 scale | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#5-te-里的状态长什么样) |
| current、按块、MXFP8 scaling | scale 取自这一步：整个张量一个；1×128 或 128×128 一块一个；每 32 个一个 E8M0 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#4-四种做法对照) |
| NVFP4 训练 | 数据 4 位（E2M1），每 16 个数一个 E4M3 的 scale，再加整个张量一个；权重按 16×16 共用 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#九降到-4-位nvfp4-训练多做的三件事) |
| 随机舍入 | 按离两边的距离定概率，舍到相邻两格之一；平均起来没有偏差 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#3-梯度随机舍入) |
| 随机 Hadamard 变换 | 量化前右乘一个正交矩阵，把块里特别大的数摊开；两个输入都乘，矩阵乘时抵消 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#4-算权重梯度之前随机-hadamard-变换) |
| `CustomRecipe` | TE 建量化器时来问的一个函数：这个量化点用哪个量化器，用来换掉量化 kernel | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#4-把自己的量化-kernel-接进-tecustomrecipe) |
| 融合 pass | 编译时在图里找出一段固定组合，换成一个融合 kernel | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#五vllm-自己的融合-pass) |
| 后端汇总表 | 模型加载完，默认日志里列出 attention、线性层、MoE 各选中了谁的一张表 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-各类算子看哪里) |
| 捕获档位 | CUDA Graph 只录一组固定的 batch 大小，实际的 batch 向上补齐 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#七与-cuda-graph-的配合) |
| 互不兼容的持久布局 | 每个候选实现要求权重或 KV cache 按自己的方式排；候选之间共用一份布局时仍能在运行中切换 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定) |
| 执行方式改写「每步定」 | 回放 CUDA Graph 时图内的选择每个捕获尺寸定一次，开编译时融合 pass 按 token 数范围在编译时定 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#4-cuda-graph-和编译会改变时间) |
| 选择层的四个条件 | 有序候选、能力自声明、必定成功的兜底、可解释可观测 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足四条) |
| 越层写法 | 选择写进了共用的模型代码、kernel 的 launch 函数或环境变量 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#八没有写进选择层的选择) |

Table: 系列概念与对应文章

## 四、常见误区

| 误区 | 事实 | 详见 |
|---|---|---|
| 手写 kernel 总比编译器生成的快 | 只在单独跑时成立；不透明的调用会挡住跨算子融合 | [《算子的实现路线》](/operator-implementation-routes.html#四一段计算怎么选) |
| 三条路线只能选一条 | 不互斥：同一张图里各段可以走不同的路线 | [《算子的实现路线》](/operator-implementation-routes.html#二三条实现路线) |
| Python 要调一个 kernel，先得把它注册成 PyTorch 算子 | Triton 写的 kernel 直接启动；只有 C++ / CUDA 写的，或要带着 schema 进编译图的才需要注册 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#2-什么情况下才需要注册成-pytorch-算子) |
| 写算子就是写 kernel | kernel 只是六样里「实现」的一步，之前要定契约，之后要测试、打包 | [《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#八别的算子多交什么) |
| 两个实现的输出不逐位相同，就有一个错了 | 两种舍入顺序差一格，都符合公式；对不对看容忍度 | [《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#3-两个都对的实现差一格) |
| 同一种量化格式的 kernel 可以运行时互换 | 每个 kernel 的权重布局不同，重排之后别的 kernel 读不了；能切换的只有读同一份权重的两个 kernel | [《低比特线性层》](/low-bit-linear-layer-operators.html#11-同一层在各-kernel-下的布局) |
| 量化 kernel 的测试和未量化的 `F.linear` 比 | 和「激活 × 解量化后的权重」比，量化误差不算 kernel 的错 | [《低比特线性层》](/low-bit-linear-layer-operators.html#八测试与验收) |
| 同样 8 bit，FP8 总比 int8 准 | 看激活的分布：没有异常值时 int8 误差 0.0117、FP8 0.0383；有异常值时 int8 0.0502、FP8 0.0258 | [《低比特线性层》](/low-bit-linear-layer-operators.html#3-激活有没有异常值int8-还是-fp8) |
| W4A16 让 prefill 也变快 | 乘加仍在 BF16 的 Tensor Core 上做，M = 4096 时 `qkv_proj` 的算力下界 208.45 µs 不变；prefill 要变快，激活也得低精度 | [《低比特线性层》](/low-bit-linear-layer-operators.html#1-这一步受访存限制还是受算力限制) |
| checkpoint 能加载，就用上了低精度的 Tensor Core | 只量化权重的后备从 Turing 起就有；H100 上的 NVFP4、Ada 上的按块 FP8 默认都按只量化权重跑 | [《低比特线性层》](/low-bit-linear-layer-operators.html#2-哪一代-gpu-能用哪种格式) |
| 一批里 adapter 越多，LoRA 的 kernel 启动越多 | vLLM 的 Triton 实现无论几个 adapter 都是 shrink、expand 各一次；按请求、按段的做法才随 adapter 数涨 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#1-判断表) |
| LoRA 槽位的显存随加载的 adapter 数涨 | 启动时按 `max_loras × max_lora_rank` 一次分配，算进模型占用，KV cache 只能用剩下的 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#3-槽位的显存账) |
| 挂 LoRA 要改基座的低比特 kernel | 基座照常走选中的 kernel；LoRA 一侧只读原始激活和槽位里的 A、B，算完加到基座输出上 | [《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#6-和低比特线性层的关系) |
| 用 `register_linear_kernel` 登记了，就会用上自己的 kernel | 它只追加到表尾，前面的候选能做就轮不到它 | [《低比特线性层》](/low-bit-linear-layer-operators.html#4-登记并让它被选中) |
| 换 attention 后端只是换一个函数 | 布局、写入、元数据、CUDA Graph 支持程度一起换 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#六现有后端各是怎么做的) |
| KV cache 每层各分配一块 | v0.35.0 里是全模型一块缓冲区，各层取视图 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#四kv-cache-在显存里怎样排) |
| FP8 KV cache 不带 scale 也一样准 | 没有 `k_scale`、`v_scale` 时取 1.0，数值小的层误差会大很多 | [《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#七fp8-与-nvfp4-kv-cache) |
| 线性注意力层的状态也随上下文增长 | 定长：Qwen3-Next 一个 GDN 层一个请求约 1.05 MiB，第 10 个 token 和第 10 万个 token 时一样大 | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#1-一个请求的状态有多少字节) |
| prefix caching 对递推状态和 KV cache 一样直接复用前面的块 | 递推状态是覆盖写的，在块边界提前存快照，prefill 也要切在块边界上 | [《线性注意力与 SSM（下）》](/linear-attention-and-ssm-state-and-integration.html#1-prefix-caching按块边界留状态快照) |
| 线性注意力层和 attention 一样，选不到 kernel 就报错 | GDN 和 Mamba2 都有 Triton 写的通用实现兜底 | [《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#5-判断表) |
| MoE 层是一个 kernel | 四段，每段有多种实现，靠激活格式等三样东西对上 | [《MoE 层（上）——算什么、怎样分段、现有实现》](/moe-layer-operators-computation-and-implementations.html#四vllm-把一层分成四段) |
| MoE 层每步都在换实现 | 专家实现构造时就定死了，每步换的只是分块参数这类不改变权重摆法的东西；DeepGEMM 与 Triton 之间，默认开着 E8M0 时也是固定的 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#5-其他每步才定的事) |
| 没有调优文件 MoE 会报错 | 用默认配置，打一条警告 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#10-默认的分块参数) |
| `--moe-backend` 指定的后端用不了会退回自动选择 | 报错；自动选择走完候选表没人答应也报错 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#8-自动选择失败时的报错) |
| H100 上加载 NVFP4 的 MoE 模型，激活也按 4 bit 算 | 9.0 上没有执行 NVFP4 激活量化的后端，选中的 Humming 或 Marlin 按 W4A16 跑 | [《MoE 层（下）——选择、调参与接入》](/moe-layer-operators-selection-and-integration.html#7-完整的判断表) |
| all-reduce 启动时选定一个实现 | 候选全部常驻，每次调用按消息大小选 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#五每次调用怎样选) |
| 通信与 GEMM 的重叠，batch 越小越该用 | 门槛都是「token 数够多才融合」：`GemmRsAr` 至少 128 个 token，`sp_all_gather_matmul` 每卡至少 1024 个 | [《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#4-vllm-里谁会用到) |
| 同一个请求的输出不该随拼批对象变 | all-reduce 的实现和采样的路径都可能随 batch 的组成变；要固定，用批不变开关和每请求的 seed | [《采样算子——每步按请求选实现》](/sampling-operators.html#十每步才选的代价) |
| 有结构化输出的请求不能走融合采样 | bitmask 在选择之前就做完，四个排除条件里没有一条和它有关 | [《采样算子——每步按请求选实现》](/sampling-operators.html#4-对选择的影响) |
| 草稿模型猜得差，投机解码的输出分布就会偏 | 拒绝采样保证每个位置的输出分布等于目标分布；草稿差只降低接受率 | [《采样算子——每步按请求选实现》](/sampling-operators.html#八投机解码的验证) |
| 推理算子加一个 `backward` 就能训练 | 还要决定保存什么、能不能重放，原地写输出的 schema 也要改成函数式 | [《带反向的算子》](/operators-with-backward.html#九测试) |
| 重计算只是用时间换显存，对算子没有要求 | 段内的随机数和有状态算子两遍不一致时梯度是错的，而且不报错 | [《带反向的算子》](/operators-with-backward.html#3-对算子的三条要求) |
| foreach 减少了读写量 | 只减少了算子调用次数，每个参数仍读写 80 字节 | [《融合优化器》](/fused-optimizer-operators.html#5-一步的账发起几次读写多少) |
| Muon 写成一个融合 kernel 就快了 | 它的时间花在矩阵乘上，不在读写上；要靠低精度的矩阵乘、把同形状的矩阵叠成一批 | [《融合优化器》](/fused-optimizer-operators.html#3-怎样写成算子瓶颈换了) |
| 状态可以都登记成 buffer | 第一次前向才创建、形状取决于配方的状态登记不了，要走 `get_extra_state` | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#1-要进-checkpoint) |
| FP8 线性层的反向也用 `gradcheck` 查 | FP8 的输出一级一级，和直通估计的梯度对不上；改成和 float32 的梯度、和参考实现各比一次 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#3-反向和重计算怎样测) |
| FP8 训练开重计算，就得用 TE 自己的 `checkpoint` | 只有 delayed scaling 需要；current、按块、MXFP8 的 scale 只由这一次的输入定，两遍前向逐位相同 | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#3-有记忆带来的麻烦换一种-recipe-还在不在) |
| 换成 MXFP8 接着训，旧 checkpoint 里的 FP8 状态不用管 | 加载 delayed scaling 存下的 `_extra_state` 仍要设 `NVTE_ALLOW_UNSAFE_PICKLE_EXTRA_STATE=1`，否则抛 `RuntimeError` | [《低精度训练算子：FP8 与 NVFP4》](/low-precision-training-operators.html#1-要进-checkpoint) |
| 开不开编译跑的是同一个 kernel | H100 上默认一个是手写 CUDA kernel，一个是 Inductor 生成的 Triton kernel | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-两种运行方式) |
| 要知道每层选了哪个 kernel，得先开 debug 日志 | 线性层、attention、MoE 选中了谁在默认日志的汇总表里；开 debug 是为了看没选上的理由，和不在表里的 RMSNorm | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-各类算子看哪里) |
| 数值不对，先切到 `--enforce-eager` 看是不是编译的问题 | 它同时改了编译、CUDA Graph 和 RMSNorm 的实现；开着编译的先只关 CUDA Graph，再关编译并把实现写死 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#3-症状三数值不对) |
| 这么多套选择机制是历史包袱，应该合成一套 | 绑的东西不同，能定的时间点就不同；满足三个条件的 vLLM IR 也被弃用了 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#三什么时候选) |
| 权重按 kernel 重排过的算子，运行中都换不了实现 | 看候选之间是否共用一份布局：`RDNAHybridW4A16LinearKernel`、`TritonOrDeepGemmExperts` 内部的两个实现读同一份权重，能切换（后者要关掉 E8M0） | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定) |
| 回退都应该打告警 | 每次调用随形状发生的回退属于正常工况，告警会淹没日志 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#5-三个问题走到底) |

Table: 常见误区与事实

## 五、通关自测

### A. 判断与计算（12 题）

1. 计算：一个新实现在 bf16 上对某个元素算出 1.8671875，参考实现的输出是 1.859375。它能通过比对吗？这个位置最多允许差几格（1 到 2 之间 bf16 相邻两个数相差 0.0078125）？

   <details markdown="1"><summary>答案</summary>

   能。差值 0.0078125，是 1 格；容忍度是 $$10^{-3} + 1.6 \times 10^{-2} \times 1.859375 = 0.03075$$。$$0.03075 \div 0.0078125 \approx 3.9$$，最多允许 3 格。依据：[《无状态小算子——RMSNorm、激活与 RoPE》的「什么样的输出算对」](/stateless-operators-rmsnorm-activation-and-rope.html#4-什么样的输出算对atol-与-rtol)。

   </details>

2. 计算：Llama 3 8B 的 `qkv_proj`（K = 4096、N = 6144）在 H100 SXM 上（BF16 989 TFLOPS，FP8 1979 TFLOPS，带宽 3.35 TB/s）。8 个请求各 decode 1 个 token（M = 8）时，BF16 和 W4A16（group_size 128）的访存下界各是多少？一段 4096 个 token 的 prefill（M = 4096）时，W4A16 和 W8A8 FP8 的算力下界各是多少？decode 小 batch 和 prefill 大 batch 各该选哪种格式？

   <details markdown="1"><summary>答案</summary>

   M = 8：BF16 读写 50,495,488 字节（权重 50,331,648 + 输入 65,536 + 输出 98,304），访存下界 15.07 µs；W4A16 的权重是 $$4096 \times 6144 \div 2 + 32 \times 6144 \times 2 = 12{,}976{,}128$$ 字节，总共约 13.14 MB，下界 3.92 µs。两者的算力下界都只有 0.41 µs，受访存限制。M = 4096：FLOPs 是 $$2 \times 4096 \times 4096 \times 6144 \approx 206.2$$ G；W4A16 仍在 BF16 的 Tensor Core 上算，算力下界 208.45 µs，和 BF16 一样；FP8 用 FP8 的 Tensor Core，下界 104.17 µs。所以 decode 小 batch 选只压权重的 W4A16；prefill 大 batch 要激活也低精度，Ada、Hopper 上是 FP8 的 W8A8，Blackwell 上是 FP4。依据：[《低比特线性层》的「这一步受访存限制还是受算力限制」](/low-bit-linear-layer-operators.html#1-这一步受访存限制还是受算力限制)、[「格式的判断表」](/low-bit-linear-layer-operators.html#4-格式的判断表)。

   </details>

3. 计算：Llama 3 8B、bf16、`max_lora_rank = 16`，所有线性层挂 LoRA（不含嵌入层和 `lm_head`），`max_loras` 从默认的 1 改成 8，槽位一共占多少显存？一步 decode 有 32 个请求，每个挂了这 8 个 adapter 之一，vLLM 在 CUDA 上每个 LoRA 线性层的 LoRA 部分启动几次 kernel？按请求循环、按 adapter 分组各要几次矩阵乘？

   <details markdown="1"><summary>答案</summary>

   rank 16 时一层每个槽位 1,310,720 个元素，2,621,440 字节，即 2.5 MiB；32 层 80 MiB；8 个槽位 640 MiB，和实际加载了几个 adapter 无关，启动时就分配。Triton 实现 2 次（shrink、expand 各一次），grid 第三维默认开 `max_loras + 1 = 9`。按请求循环 32 × 2 = 64 次，按 adapter 分组 8 × 2 = 16 次。依据：[《LoRA：按请求挂不同 adapter 的线性层》的「槽位的显存账」](/lora-operators.html#3-槽位的显存账)、[「判断表」](/lora-operators.html#1-判断表)。

   </details>

4. 计算：块大小 4，一个请求的 `block_table` 行是 [5, 2, 7]，已有 9 个 token。下一步 decode 的新 token 写到哪个 slot？这个请求什么时候需要调度器分配新块？

   <details markdown="1"><summary>答案</summary>

   新 token 的位置是 9：9 // 4 = 2，第 2 列是块 7，块内偏移 1，slot = 7 × 4 + 1 = 29。位置 10、11 写到 slot 30、31；位置 12 要第 3 列，块表里还没有，那一步之前调度器要先分配一个新块。依据：[《attention 后端与 KV cache（上）》的「block、block_size、block_table、slot_mapping」](/attention-backends-layout-write-and-read.html#4-blockblock_sizeblock_tableslot_mapping)。

   </details>

5. 计算：Qwen3-Next 有 48 层，每 4 层 1 层 attention、3 层 GDN；GDN 层的 conv_state 是 `(3, 8192)`、ssm_state 是 `(32, 128, 128)`，attention 层 2 个 KV head、head 维度 256，全部 bf16。一个请求在一个 GDN 层的状态占多少字节？上下文 32K（32768 个 token）时，36 层 GDN 的状态和 12 层 attention 的 KV 各是多少？vLLM 为什么把 attention 的 `block_size` 从默认的 64 调到 576？

   <details markdown="1"><summary>答案</summary>

   conv_state $$3 \times 8192 \times 2 = 49{,}152$$ 字节，ssm_state $$32 \times 128 \times 128 \times 2 = 1{,}048{,}576$$ 字节，合计 1,097,728 字节，约 1.05 MiB。36 层 GDN 共 37.7 MiB，和上下文长度无关；attention 每层每 token 的 KV 是 $$2 \times 2 \times 256 \times 2 = 2048$$ 字节，12 层、32768 个 token 是 768 MiB。所有 KV cache 组共用一个块池、一套块号，各组的页必须一样大：$$64 \times \lceil 1{,}097{,}728 / (64 \times 2048) \rceil = 64 \times 9 = 576$$，attention 一页 1,179,648 字节，GDN 页补齐 7.46%。依据：[《线性注意力与 SSM（下）》的「一个请求的状态有多少字节」](/linear-attention-and-ssm-state-and-integration.html#1-一个请求的状态有多少字节)、[「和 KV cache 共用一个块池」](/linear-attention-and-ssm-state-and-integration.html#3-和-kv-cache-共用一个块池)。

   </details>

6. 计算：3 个 token、3 个专家、top-2，三个专家分到 2、1、3 行，块大小取 2。补齐后的索引数组多长？补位填什么值？

   <details markdown="1"><summary>答案</summary>

   各补齐到 2 的倍数是 2、2、4，共 8。补位填 M × top_k = 3 × 2 = 6，它不是任何合法的展平下标。依据：[《MoE 层（上）——算什么、怎样分段、现有实现》的「补齐到块大小」](/moe-layer-operators-computation-and-implementations.html#4-补齐到块大小)。

   </details>

7. 计算：Llama 3 8B、bf16、TP = 4，单机 H100、默认开关、不开编译。一步 64 个请求的 decode 和一步 8192 个 token 的 prefill，一次 all-reduce 的消息各多大，各走哪个实现？

   <details markdown="1"><summary>答案</summary>

   decode：64 × 4096 × 2 = 512 KiB，不超过 FlashInfer 在 4 卡上的 2 MiB 上限，走 FlashInfer。prefill：8192 × 4096 × 2 = 64 MiB，FlashInfer（上限 2 MiB）、vLLM custom（小于 8 MiB）、PyTorch 对称内存（不超过 32 MiB）都不接，走 pynccl。依据：[《通信算子——all-reduce 及其与计算的重叠》的「卡数不同，分界也不同」](/communication-operators-all-reduce-and-overlap.html#3-卡数不同分界也不同)。

   </details>

8. 计算：投机解码的草稿是贪心的，某个位置的草稿 token 是 token 2，目标分布 p = [0.1, 0.6, 0.2, 0.1]。这个草稿被接受的概率是多少？被拒后从什么分布重采样？这个位置最终输出 token 1 的概率是多少，和 p 对得上吗？

   <details markdown="1"><summary>答案</summary>

   贪心草稿的 q 只在 token 2 上为 1，接受概率 $$\min(1, 0.2 / 1) = 0.2$$。剩余分布是 p − q 的正部 [0.1, 0.6, 0, 0.1]，归一化为 [0.125, 0.75, 0, 0.125]。输出 token 1 的概率是 $$\min(p_1, q_1) = 0$$ 加上被拒概率 0.8 乘 0.75，等于 0.6，正好是 $$p_1$$。依据：[《采样算子——每步按请求选实现》的「投机解码的验证」](/sampling-operators.html#八投机解码的验证)。

   </details>

9. 计算：Llama 3 8B、8192 个 token、bf16。SwiGLU 一段用原语写法每层为反向保存多少？换成 Megatron-LM 只存输入的 SwiGLU，再打开 `fp8_input_store` 呢？32 层一共省多少？

   <details markdown="1"><summary>答案</summary>

   一个 [8192, 14336] 的 bf16 张量是 224 MiB。原语写法存三个，672 MiB。Megatron-LM 的 SwiGLU 只存 [8192, 28672] 的输入，FP8 下每个元素 1 字节，224 MiB。每层省 448 MiB，32 层省 14 GiB。依据：[《带反向的算子》的「SwiGLU 三种写法各存多少」](/operators-with-backward.html#2-swiglu-三种写法各存多少)。

   </details>

10. 判断并说明：构造 `torch.optim.AdamW(model.parameters(), lr=3e-4)`，模型在 CUDA 上，用的是 fused 实现，每个参数读写 28 字节。

    <details markdown="1"><summary>答案</summary>

    错。`fused`、`foreach` 都不指定时，CUDA 上用 foreach：每个（设备，类型）组 9 次算子调用，每个参数仍读写 80 字节，另有一份和全部参数一样大的临时张量。要 28 字节得显式传 `fused=True`。依据：[《融合优化器》的「没有指定时默认用哪种」](/fused-optimizer-operators.html#3-没有指定时默认用哪种)、[「一步的账：发起几次、读写多少」](/fused-optimizer-operators.html#5-一步的账发起几次读写多少)。

    </details>

11. 计算：一个激活张量每行 256 个元素，第 5 列是通道异常值 50000，其余元素大致服从标准正态分布。用 E4M3（最大 448，最小正规数 $$2^{-6}$$，最小次正规数 $$2^{-9}$$）、整个张量一个 scale（scale = 448 / amax）量化时，其余元素中绝对值小于多少的会被舍成 0？约占几成？绝对值在多大以下的落进次正规数区？换成 MXFP8（每 32 个一块）呢？

    <details markdown="1"><summary>答案</summary>

    scale = 448 / 50000 = 0.00896。乘上 scale 后小于 $$2^{-10} \approx 0.000977$$（最小次正规数的一半）的舍成 0，即原值 $$|x| < 0.000977 / 0.00896 \approx 0.109$$；标准正态里这样的数约占 8.7%（配套脚本里 8 行一共 2040 个这样的元素，170 个变成 0，8.3%）。乘上 scale 后小于 $$2^{-6}$$ 的进次正规数区，即 $$|x| < 0.0156 / 0.00896 \approx 1.74$$，标准正态里九成以上的数都在这里，有效位数比正规数少。MXFP8 时，不含异常值的 7 块各按自己的 amax（约 2 到 3）定 scale，元素都留在正规数区；只有和异常值同一块的 31 个元素还按 50000 定 scale，每行约 2.7 个变成 0（实验里 26 个）。依据：[《低精度训练算子：FP8 与 NVFP4》的「有一列特别大：块越小越好」](/low-precision-training-operators.html#2-有一列特别大块越小越好)。

    </details>

12. 计算：GDN 的块长 64，块内每个 token 的 $$g = -2$$，块内累计 $$G$$ 单调递减，衰减比是 $$e^{G_i - G_j}$$；fp32 的 `exp` 在自变量超过约 88.72 时上溢成 inf。先对整个 64 × 64 的 $$G_i - G_j$$ 取指数、再乘因果掩码，会出现多少个 inf，乘完掩码变成什么？末状态和输出各会怎样？

    <details markdown="1"><summary>答案</summary>

    $$j > i$$ 时 $$G_i - G_j = 2(j - i)$$，超过 88.72 要 $$j - i \ge 45$$，这样的 $$(i, j)$$ 有 $$19 + 18 + \dots + 1 = 190$$ 对，取指数后是 190 个 inf，乘掩码的 0 得 NaN。解方程组的 `solve_triangular` 只读下三角，右上角的 NaN 进不了 `U`，末状态是对的；输出里 `(q @ k.T) * Gam * causal` 把 NaN 留在右上角，再乘 `U` 时摊进整行，第 0 到 18 行全是 NaN。所以只比末状态的测试抓不到它。先用 `masked_fill` 把 $$j > i$$ 设成 −∞ 再取指数，右上角是精确的 0；用 `torch.where` 在取指数之后选，前向不出 NaN，反向仍会出 0 × inf。依据：[《线性注意力与 SSM（上）》的「块内衰减比：先掩码，再取指数」](/linear-attention-and-ssm-prefill-and-decode-kernels.html#4-块内衰减比先掩码再取指数)。

    </details>

### B. 跨篇综合（5 题）

1. 同一套部署（Llama 3 8B 的 GPTQ 4 bit 版本，默认配置）从 H100 换到 compute capability 10.0 的 B200：`qkv_proj` 的 kernel、attention 后端、RMSNorm 的实现、CUDA Graph 的捕获档位，各会怎样？哪些变化需要重新加载或重新捕获？

   <details markdown="1"><summary>答案</summary>

   [《低比特线性层》](/low-bit-linear-layer-operators.html#3-候选表与排序的依据)：H100 选 `MacheteLinearKernel`，它和 `CutlassW4A8LinearKernel` 都要求算力正好是 90，B200 上落到 `MarlinLinearKernel`；权重按 Marlin 的布局重排，这发生在加载时。[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html#2-cuda-的优先级表)：优先级表按 compute capability 给，H100 默认 `FLASH_ATTN`，B200 默认 `FLASHINFER`，KV cache 按新后端的要求分配，元数据和 CUDA Graph 的支持级别跟着变。[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#2-开编译参考实现能被融合)：RMSNorm 什么都不绑，默认开编译时两块卡上都是参考实现的原语交给 Inductor。[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#1-录一次放很多次)：数据中心 Blackwell 上平台给了另一组默认的捕获档位。这些都是启动时一次性的决定，换卡等于重新启动，权重重排、KV cache 分配、编译和捕获全部重做。

   </details>

2. 给一块树外的新硬件做适配，目标是把一个 W4A16 的 Llama 跑起来，之后还要支持多 LoRA 服务和一个 GDN 混合模型。RMSNorm 与激活、量化线性层、attention、all-reduce、LoRA、GDN 层各自最少要做什么？哪些可以先不做、用回退？

   <details markdown="1"><summary>答案</summary>

   RMSNorm 与激活：可以什么都不做。`CustomOp` 的 `forward_oot` 在基类里转调 `forward_native`，原语能跑就能用（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-每个平台的方法里写什么)）。量化线性层：必须做。候选表里没有这个平台的键，选择函数取到空表直接抛 `ValueError`；要用 `register_linear_kernel` 登记一个 kernel，实现四个方法（[《低比特线性层》](/low-bit-linear-layer-operators.html#4-登记并让它被选中)）。attention：必须做。它没有兜底，平台的 `get_attn_backend_cls` 返回空串时抛 `ValueError`；要交一个后端的三个类，`_cudagraph_support` 可以先设 `NEVER`（[《attention 后端与 KV cache（下）》](/attention-backends-selection-and-integration.html#6-rocmcpuxpu-的做法)）。all-reduce：单卡不需要；多卡时树外平台换掉整个 communicator（[《通信算子——all-reduce 及其与计算的重叠》](/communication-operators-all-reduce-and-overlap.html#3-不改-vllm-仓库换掉整个-communicator)）。LoRA：必须做，但没有候选表可插：在平台类的 `get_punica_wrapper()` 里返回自己的 `PunicaWrapperBase` 子类，至少实现六个方法，`PunicaWrapperCPU` 用 PyTorch 原语写成，可以当起点（[《LoRA：按请求挂不同 adapter 的线性层》](/lora-operators.html#6-加一种-lora-kernel)）。GDN 层：树外平台（不是 CUDA、ROCm、XPU）上，后端设成 `auto` 时 `_resolve_gdn_prefill_backend` 返回 Triton，有 Triton 写的通用实现兜底，Triton 能在这块硬件上跑就能先用（[《线性注意力与 SSM（上）》](/linear-attention-and-ssm-prefill-and-decode-kernels.html#2-gdn-prefill-的-kernel)）。更大的替换用 `PluggableLayer.register_oot` 换整个层的类（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#3-pluggablelayer-与按硬件分开的模型目录)）。平台不能原样启动 Triton 时，这一层要自己写 prefill、decode 两套 kernel。先做哪个的依据是有没有兜底：有原语或通用实现兜底的可以后做，绑持久布局的两类没有兜底，必须先做。

   </details>

3. 用户报告：同一个请求、同样的参数，单独发和高峰期发得到的输出不同。按本系列的内容，差异可能出在哪几类算子上？各用什么开关固定？固定之后付出什么？

   <details markdown="1"><summary>答案</summary>

   [《采样算子——每步按请求选实现》的「每步才选的代价」](/sampling-operators.html#十每步才选的代价)给了两处：和不同的请求拼批，token 数不同，all-reduce 走的实现不同，浮点加法顺序不同，隐藏状态的末位可能不同；和一个带 seed 或贪心的请求拼在一批，采样从融合换到分步，随机数来源不同，抽到的 token 可能不同（分布相同）。开了投机解码时，同一批里只要有一个请求带草稿 token，整批走 `RejectionSampler`（[「每步怎样选中它」](/sampling-operators.html#4-每步怎样选中它)）。挂了 LoRA 时，shrink 默认用原子加累加 split-K 的各份，顺序不固定，同样的输入两次结果可能差最后一位（[《LoRA》的「shrink 与 expand」](/lora-operators.html#5-shrink-与-expand为什么分开各怎样分块)）。固定的办法：`VLLM_BATCH_INVARIANT=1` 把顺序不固定的 all-reduce 候选关掉，all-reduce + RMSNorm 的融合也随之关闭，LoRA 的 split-K 改成先写进临时张量、再按固定顺序相加；给请求带上 `seed`，它所在的批都走由（seed，位置）决定噪声的 Gumbel kernel。同一个开关还会影响别的算子：RMSNorm 的 `forward_cuda` 在批不变模式下调专门的 kernel（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html#3-每个平台的方法里写什么)），attention 的选择会筛掉没声明支持批不变的后端，线性注意力的后端不支持时直接报错。代价是放弃按消息大小选最快的实现和融合采样。排查时先按[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html#2-各类算子看哪里)确认两次请求实际走的实现。

   </details>

4. 把《无状态小算子——RMSNorm、激活与 RoPE》里手写的 CUDA RMSNorm kernel 用到 Megatron-LM 的训练里，训练开了激活重计算和 FP8。要改哪些东西，验收做哪几项？FP8 用 delayed scaling 和用 MXFP8 时，重计算的处理有什么不同？

   <details markdown="1"><summary>答案</summary>

   [《带反向的算子》](/operators-with-backward.html#4-什么时候选哪种)的例子 3：前向是外部 kernel，并且要让编译器认得它，用 `custom_op` 加 `register_autograd`。推理用的那个算子把结果写进调用者传入的输出，schema 里声明了修改参数，`register_autograd` 不接受，要先做一个函数式的、多返回每行 $$r$$ 的版本；`setup_context` 存 `x`、`weight` 和 $$r$$；反向再写一个融合 kernel。还要补一条 float64 的路径给 `gradcheck`。验收：手算的四个数核对、`gradcheck`、`opcheck`（样例输入要有需要梯度的）、反向 kernel 和原语版的数值比对，再开、关重计算比梯度。换进 Megatron-LM 用 `--spec` 换掉层里的两个归一化，参数的名字、形状和初始化不动，换完看图上的节点名（[「Megatron-LM：用 `--spec` 换掉两个归一化」](/operators-with-backward.html#4-megatron-lm用---spec-换掉两个归一化)）。重计算方面，RMSNorm 没有随机数也没有跨步状态，本身可重放。同一段里的 Transformer Engine FP8 线性层要看 recipe：delayed scaling 时要用 Transformer Engine 自己的 `checkpoint` 包这一段，否则第二遍前向用的是更新后的 scale，梯度是错的而且不报错；Megatron-LM 在配置了 FP8 时就改用它（[《低精度训练算子：FP8 与 NVFP4》的「重计算：第二遍前向要用第一遍的状态」](/low-precision-training-operators.html#2-重计算第二遍前向要用第一遍的状态)）。MXFP8 的 scale 只由这一次的输入定，第二遍前向和第一遍逐位相同，TE 的暂存、换回、恢复三个方法对它直接返回（[「有记忆带来的麻烦，换一种 recipe 还在不在」](/low-precision-training-operators.html#3-有记忆带来的麻烦换一种-recipe-还在不在)）。

   </details>

5. 一个 FP8 静态量化的 Llama 部署在 H100 上，默认开编译。部署者为了「用上手写 kernel」，把 `rms_norm` 换成了 `vllm_c`。「加残差 + RMSNorm + 量化」这一段会发生什么？怎样确认？要做到一个 kernel 有哪两条路？

   <details markdown="1"><summary>答案</summary>

   [《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)：默认时三步全是原语，Inductor 融成一个 kernel，每元素 7 字节。换成 `vllm_c` 后，图里是一个不透明的外部调用，Inductor 对它前后都不融；没有融合 kernel 时是两个 kernel、11 字节。但候选表首项不是 `native` 正是打开 RMSNorm 与量化融合 pass 的条件之一，`RMSNormQuantFusionPass` 会把「`fused_add_rms_norm` 后接静态 FP8 量化」换成手写的融合 kernel，回到一个 kernel；模式匹配不上时才停在两个 kernel。确认办法见[《算子的运行与排障》的「确认融合有没有生效」](/operator-runtime-and-troubleshooting.html#6-确认融合有没有生效)：info 日志里最终的候选表，debug 日志里 `fusion pass matches` 的匹配数（命中编译缓存时没有），最后用 profiler 看这一段实际启动了几个 kernel、名字是不是 `triton_` 开头。带残差的归一化用的是另一张表 `fused_add_rms_norm`，只改 `rms_norm` 换不掉它。候选表进编译缓存键，改了它会重新编译。两条路：保持默认交给 Inductor（对任何后继操作都适用），或者手写融合 kernel 加融合 pass（每种组合都要人写）。另外 `--ir-op-priority` 已弃用，用了会打警告（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#4-满足了三条仍被弃用)）。

   </details>

### C. 面试题（9 题）

1. 你写了一个又对又快的 CUDA kernel，要让 vLLM 跑模型时真的调到它，还差什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 六样：契约（公式加容忍度，一份原语写的参考实现）、实现、选择、与编译器的接口（schema、Fake 实现）、测试（和参考实现比、`opcheck`）、交付（`.so`、wheel、stable ABI）。C++ / CUDA 写的 kernel 要注册成 PyTorch 算子，Python 里才调得到；Triton 写的可以直接启动，但要带着 schema 进编译图时也得登记。(2) 先问它绑了什么：什么都不绑的走 `CustomOp`；绑权重布局的要交重排函数和能力声明，进候选表；绑每个请求 adapter 的要写一个 `PunicaWrapper`，从平台类返回；绑 KV cache 的要交整个后端；绑定长递推状态的要写 `MambaBase` 的层和 builder，prefill、decode 各一套 kernel；绑本步属性的要交 `should_*`。(3) 绑什么决定什么时候被选：构造时、加载时还是每次调用。(4) 开编译时一个不透明的 kernel 会挡住融合，要算整张图的账。(5) 最后确认线上真的选中了它。
   **追问方向**：没有 Fake 实现会怎样；容忍度怎么定；开编译时默认为什么不用你的 kernel；kernel 用 Triton 写时还要不要注册。
   **好答案与一般答案的区别**：一般答案说「注册成 PyTorch 算子，在模型里调」；好答案先按绑什么分类，再说每一类多交什么、错了在什么时候暴露。依据：[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「别的算子多交什么」](/operator-integration-pytorch-and-vllm.html#八别的算子多交什么)。

   </details>

2. vLLM 里选一个实现有 `CustomOp`、候选表、LoRA 的 `PunicaWrapper`、attention 后端、线性注意力层的后端枚举、MoE 的 oracle、all-reduce 的判断链好几套写法，为什么不合成一套？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 各类算子的实现绑的东西不同，能做决定的时间点就不同：绑互不兼容持久布局的最晚在构造或加载时定，定了不能换；绑本步属性的最早到调用时才能定；什么都不绑的哪个时间点都行。(2) 同时绑两样的拆成两次定：MoE 构造时选专家实现、每步查分块参数；LoRA 构造时按平台定 wrapper、每步重建编号表；线性注意力层构造时定后端和 prefill kernel、每步按 batch 的组成选 decode kernel。共用一份持久状态的候选可以分段选。(3) 执行方式又会改写时间点：回放 CUDA Graph 时图内的每步选择变成每个捕获尺寸定一次。(4) 每套机制回答的是同样的五个问题，可以用四个条件评判，但没有一套四条全满足。(5) vLLM IR 是为「同一算子多个实现」专门设计的，满足前三条，仍被弃用：上游改成每家硬件一份模型代码、融合写进模型之后，这一层要选的东西少了。
   **追问方向**：哪些机制有兜底、为什么；部署者能覆盖到什么程度；如果让你重新设计，哪些可以统一。
   **好答案与一般答案的区别**：一般答案说「历史原因」；好答案用「绑什么 → 什么时候定」解释每一套为什么长成这样，并能指出各套在可观测性和覆盖方式上的具体缺口。依据：[《多实现的选择与回退》的第三章](/multiple-implementations-selection-and-fallback.html#三什么时候选)。

   </details>

3. 同一个算子有哪些实现方式？手写 kernel 是不是最快的？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三条路线：原语组合、直接手写、调外部库，不互斥；另外要定怎样和前后的算子融合：编译器自动融合、图上按模式替换、在模型代码里直接调融合算子。(2) 不开编译时手写 kernel 单点快：`rms_norm` 从 8 个 kernel、每元素 36 字节变成 1 个、4 字节。(3) 开编译时参考实现能被融合：三步一个 kernel、7 字节；手写的不透明调用把它拆成两个、11 字节。(4) 所以带宽受限的小算子交给编译器，贴着硬件代际的矩阵乘、attention、MoE 专家计算调库或手写。(5) 手写打断融合时补融合 kernel：用 pass 换进图，或写进模型代码。
   **追问方向**：不透明算子的四项代价；融合写进模型代码的代价；一个团队该维护几种技术栈。
   **好答案与一般答案的区别**：一般答案比较单个 kernel 的速度；好答案用读写字节数把「快不快」放到整张图上算，并说得出默认值为什么随开不开编译变。依据：[《算子的实现路线》的「路线与融合办法的组合」](/operator-implementation-routes.html#1-路线与融合办法的组合)。

   </details>

4. MoE 层「用哪个实现」为什么要分两次定？同一个按块 FP8 的 MoE 模型，在 H100 上只开张量并行、开了专家并行、换到 B200 上，各选到哪个专家实现？能不能让它每步在两个专家实现之间切换？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) MoE 层绑三样：专家权重的布局、跨卡通信方式构造时就定了，本步的 token 数每步才知道。所以构造时由对应格式的 oracle 排候选、每个专家类过 `is_supported_config` 的 14 项检查，选中之后转换权重、拼成 `FusedMoEKernel`，不能再换；每步只在不改变权重摆法和激活格式的范围内定分块参数、要不要排序、共享专家的重叠顺序。(2) 部署要先换算成 oracle 的输入：两个量化键、激活格式、并行配置。H100 只开张量并行时 Triton 被提到最前，选 `TritonExperts`；`ep_size` 大于 1 时 FlashInfer CUTLASS 被提到最前，选 `FlashInferExperts`；B200 上选 TRT-LLM，不用 all2all kernel 是 Monolithic 版，用 FlashInfer one-sided 是 Modular 版。(3) 每步切换的前提是两个实现读同一份权重：`TritonOrDeepGemmExperts` 的两个实现吃同一份按块 FP8 权重，所以能每步选，前提是设 `VLLM_USE_DEEP_GEMM_E8M0=0`：默认开着 E8M0 时 scale 已经处理成 DeepGEMM 要的形式，固定用 DeepGEMM；Triton 和 Marlin 不行，Marlin 要先 `gptq_marlin_moe_repack` 重排。低比特线性层的 `RDNAHybridW4A16LinearKernel` 是同一个道理。(4) 开了 CUDA Graph 时，每步的决定只在捕获时执行，token 数是捕获尺寸。
   **追问方向**：Hopper 上分块 FP8 为什么张量并行偏好 Triton（源码没有写原因）；`--moe-backend` 指定的后端不支持时怎样；加一种专家实现要写哪九个方法。
   **好答案与一般答案的区别**：一般答案说「按硬件选最快的」；好答案把两次决定各绑什么讲清楚，能从并行方式推出激活格式再推出候选，并用「是否共用一份权重」说明能不能每步切换。依据：[《MoE 层（下）——选择、调参与接入》的「完整的判断表」](/moe-layer-operators-selection-and-integration.html#7-完整的判断表)、[「其他每步才定的事」](/moe-layer-operators-selection-and-integration.html#5-其他每步才定的事)。

   </details>

5. 给一块新硬件写一个 attention 后端，要交哪些东西？CUDA Graph 怎么处理？如果要接的是混合模型里的线性注意力层，有哪些不同？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三个类：`AttentionBackend`（能力声明、对 KV cache 的布局和块大小提要求）、`AttentionMetadataBuilder`（每步一次 `build`）、`AttentionImpl`（每层每步一次写、一次读）。(2) 先定 KV 的排法，能沿用「K、V 拼在最后一维」就沿用现成的写入函数。(3) 正确性和连续历史上的参考实现比，先过纯 decode，再过 prefill 和混合 batch，块号要打乱。(4) CUDA Graph：`_cudagraph_support` 先设 `NEVER`，再把 `forward` 里的分配和随数据变的分支挪进 `build`，逐级提高；每步变化的张量原地改写，补齐的行不能影响结果。(5) 登记进枚举和平台的优先级表；选不到没有兜底。(6) 线性注意力层：后端只有声明类和 builder，计算写在层里，层继承 `MambaBase` 给出状态的形状和类型，计算包成注册算子并加进 `_attention_ops`；状态定长、从同一个块池分页，页大小要和 attention 对齐；prefill 按块扫描、decode 单步更新，两套 kernel 读写同一个槽位；整图 CUDA Graph 只用于纯 decode；prefix caching 要在块边界存快照，投机解码每个草稿 token 一个槽位。
   **追问方向**：`plan` 这类要看本步数据的工作放在哪；全模型的支持级别怎么定；什么时候该新写一个后端而不是在旧后端里加分支；线性注意力层的单步 kernel 测试为什么要同时比状态。
   **好答案与一般答案的区别**：一般答案只讲 attention kernel；好答案把状态的布局、写入、元数据和 kernel 当成一个整体来交，给出从 `NEVER` 逐级提高的落地顺序，并说得出追加写和覆盖写的状态在 prefix caching、投机解码上的差别。依据：[《attention 后端与 KV cache（下）》的「一个后端的三个类」](/attention-backends-selection-and-integration.html#三一个后端的三个类)、[《线性注意力与 SSM（下）》的「和 attention 后端对照」](/linear-attention-and-ssm-state-and-integration.html#1-和-attention-后端对照后端只有两个类)。

   </details>

6. 把一个推理算子改成能训练的，要多做什么？训练时显存不够，从算子的角度有哪些办法？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 多三样：反向、为反向保存的张量、可重放。(2) 写反向五种方式，按前向能不能用原语拼、保存量和 kernel 数是否成问题、编译器能不能解决、要不要 schema 来选。(3) 保存量要乘层数：SwiGLU 一段原语写法每层 672 MiB，32 层 21 GiB，峰值在前向结束时。(4) 省法：只存输入（448 MiB）、存低精度（224 MiB，动了反向的数值）、卸载到 CPU、整段重计算。(5) 重计算要求段内可重放；随机数和 delayed scaling 的 scale 是两个要专门处理的状态。(6) 测试四类：`gradcheck`、`opcheck`、和参考答案比数值、开关重计算比梯度。(7) 换进训练框架时参数的名字、形状、初始化不动，只换 `forward`，换完看图上的节点名确认。
   **追问方向**：`gradcheck` 过了还可能错在哪；原地写输出的推理 schema 为什么不能直接用；优化器的显存怎么省；FP8 换成 current scaling 后重计算还要不要特殊处理；挂上 LoRA 为什么又要多存一份输入。
   **好答案与一般答案的区别**：一般答案停在「写一个 `backward`」；好答案算得出保存量，并知道哪些错误程序不会报。依据：[《带反向的算子》的「为反向保存的张量」](/operators-with-backward.html#七为反向保存的张量)、[「重计算」](/operators-with-backward.html#八重计算不存用时再算)。

   </details>

7. 首选的实现用不了时，应该静默回退还是报错？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 看失败的粒度和时间点。(2) 每次调用随形状或参数发生的回退属于正常工况，静默，但留计数或 debug 日志。(3) 启动时一次性决定的：有兜底就回退并打 warning、列出每个候选的理由；没有兜底就报错并附全部理由。(4) 部署者显式指定的实现不可用时报错；GDN 的 `--gdn-prefill-backend` 是反例，指定的不满足条件时告警后退回 Triton。(5) 兜底的代价：性能（W4A16 解量化兜底约 8.8 倍）、显存与速度二选一、掩盖首选实现的失效。
   **追问方向**：为什么绑持久布局的三套都没有兜底；回退了怎么让人知道比例；显式指定时退回自动选择有什么问题；FP8 recipe 为什么也没有兜底。
   **好答案与一般答案的区别**：一般答案选一边；好答案给出判断树，并能用具体的倍数说明为什么有的地方报错比回退好。依据：[《多实现的选择与回退》的第五章](/multiple-implementations-selection-and-fallback.html#五选不到时悄悄换还是报错)。

   </details>

8. 线上一个算子结果不对或者变慢了，你按什么顺序查？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先分启动失败和运行异常。(2) 运行异常先确认实际跑的是哪个实现：默认日志里的汇总表列出 attention、线性层、MoE 各选中了谁；没选上的理由和 RMSNorm 的选择带 debug 日志重启一次看；构造时选的读层对象；每步才选的对照判断条件；最后用 profiler 看实际启动的 kernel。(3) 数值先看差多少，在容忍度内的不用修；超出的做隔离实验，从现在的运行方式出发，一次只改一样：开着编译的先只关 CUDA Graph，再关编译并把 `custom_ops` 写死成 `none`、两张候选表写死成 `native`；本来就不开编译的，只换实现。(4) 四类症状各修在一层：起不来修交付或签名；选错或回退修配置或能力声明；数值超出容忍度修 kernel；变慢先看是不是回退、融合没发生或缓存键变了。(5) 训练侧还有「不报错但梯度错」：先关重计算，再把 FP8 换回 bf16，再把优化器换成最普通的循环，每一步比同一批数据下的梯度。
   **追问方向**：为什么不能从没有跳过日志推断选中了谁；为什么直接切 `--enforce-eager` 说明不了问题；同一个请求随拼批对象变是不是 bug；开不开编译结果不同怎么归因。
   **好答案与一般答案的区别**：一般答案直接怀疑 kernel；好答案先确认选中了谁，并知道每类算子的选择结果各在哪里看。依据：[《算子的运行与排障》的第九章](/operator-runtime-and-troubleshooting.html#九按症状查)。

   </details>

9. FP8 训练里，delayed scaling、current scaling、按块缩放、MXFP8 各从哪里拿 scale？在 H100 和 B200 上各该选哪个，选错了会出什么问题？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) delayed 用前几步的 amax 历史定这一步的 scale，状态存在模块的 `fp8_meta` 里、进 checkpoint；另外三种的 scale 都取自这一步：current 整个张量一个，按块 1×128 或 128×128 一个，MXFP8 每 32 个一个 E8M0 指数。(2) 跨步状态带来三条约束：重计算要换回状态、多卡要同步 amax、CUDA Graph 下更新放在回放之外；无状态的三种都没有。(3) 粒度只在量级差很多时起作用：scale 取 2 的幂时只改指数不改尾数，同一个 scale 管的数都在正规数区时，三种结果逐位相同；跨行量级差到 $$10^5$$，或者行内有一列通道异常值，整个张量一个 scale 会把小的数舍成 0，块越短被拖累的数越少。误差要按行统计，全局误差会被最大的那几个数主导。(4) 反向格式也不同：delayed 和 current 默认反向用 E5M2，按块和 MXFP8 全程 E4M3，梯度误差约差一倍；反向做两次矩阵乘，只新量化梯度，1×128、1×32 的块还要按列再量化一份。(5) 选择：B200（SM 10.x）用 MXFP8，H100 上激活有尖峰或要 `torch.compile` 时不选 delayed，量级差大时用按块（要 CUDA ≥ 12.9）。硬件不支持时 `check_recipe_support` 直接报错，不回退。
   **追问方向**：delayed scaling 的 checkpoint 怎样存、加载时为什么默认被拒；为什么 `Float8BlockScaling` 要求三个矩阵乘都打开分段累加；current scaling 每次量化多读一遍输入，代价算在哪。
   **好答案与一般答案的区别**：一般答案说「粒度越细越准」；好答案说得出粒度在什么输入下才有用、怎样量化比较，并把 scale 的来源和重计算、多卡、CUDA Graph 的约束对上。依据：[《低精度训练算子：FP8 与 NVFP4》的「块分多小才有用」](/low-precision-training-operators.html#六块分多小才有用)。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出各篇各讲什么；知道契约、参考实现、六样、`CustomOp`、候选表、LoRA 的槽位与编号表、attention 后端、递推状态、oracle、`should_*`、拒绝采样、保存的张量、跨步状态这些名词 |
| 掌握 | A 组能不翻书答对 10 题以上<br/>B 组能解释每题里每类算子的结论来自它绑了什么<br/>下面的动手任务至少完成两个，其中一个是训练侧的 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释各篇里反直觉的结论（开编译时默认不用手写 kernel、低比特线性层没有兜底、LoRA 的 kernel 启动次数和 adapter 数无关、线性注意力层的状态回不到过去、带 seed 的请求让整批换采样路径、`gradcheck` 过了梯度仍可能错、满足三个条件的选择层被弃用）为什么成立<br/>拿到一类没讲过的算子，能先说出它绑了什么、最晚什么时候定、要多交什么 |

Table: 掌握程度的判据

动手任务对应总纲「最终目标」里的各项。前几项先在 CPU 上用 PyTorch 做出最小版本，有对应硬件时再接进真实的引擎：

| 任务 | 要交出的东西 | 看哪几节 | 验收 |
|---|---|---|---|
| 给 vLLM 加一种低比特线性层 kernel | 一种打包布局<br/>PyTorch 写的重排函数和参考前向<br/>实现四个方法的包装类<br/>候选表里的位置和理由 | [最小实现](/low-bit-linear-layer-operators.html#三自己写一个最小实现)<br/>[现有实现的做法](/low-bit-linear-layer-operators.html#四现有实现的做法)<br/>[基类的方法](/low-bit-linear-layer-operators.html#1-基类的方法)<br/>[写一个新 kernel 的清单](/low-bit-linear-layer-operators.html#5-写一个新-kernel-的清单) | 重排和参考逐元素相等<br/>前向和「激活 × 解量化后的权重」在容忍度内一致<br/>选择测试选到它 |
| 把一个手写 kernel 接进 vLLM | 选一种 Python 入口，注册的要写 schema 和 Fake 实现<br/>`CustomOp` 子类的 `forward_native` 与平台方法<br/>一组测试 | [三种入口](/operator-integration-pytorch-and-vllm.html#1-三种入口)<br/>[注册成 PyTorch 算子](/operator-integration-pytorch-and-vllm.html#三注册成-pytorch-算子)<br/>[每个平台的方法里写什么](/operator-integration-pytorch-and-vllm.html#3-每个平台的方法里写什么)<br/>[测试与验收](/operator-integration-pytorch-and-vllm.html#六测试与验收) | 断言选中的是自己的方法<br/>和 `forward_native` 在容忍度内一致<br/>`opcheck` 通过<br/>开、不开编译各跑一遍，选到的是想要的那个 |
| 给一块新硬件写一套 LoRA kernel | 槽位布局：A 是否转置、B 是否已乘 s、rank 补到多少<br/>按请求循环的参考与一个 gather 版<br/>编号表的构造<br/>`PunicaWrapperBase` 子类与平台类的 `get_punica_wrapper()` | [四个最小版本](/lora-operators.html#三自己写四个-pytorch-版本与一个-triton-kernel)<br/>[vLLM 的 Triton kernel](/lora-operators.html#4-vllm-的-triton-kernel排序后按组取行)<br/>[每一步的编号表](/lora-operators.html#4-每一步的编号表)<br/>[加一种 LoRA kernel](/lora-operators.html#6-加一种-lora-kernel) | 和逐 adapter 循环的参考在容忍度内一致（bf16 层测试 rtol = 3e-2、atol = 2e-2）<br/>「不挂」的行和基座一致<br/>启动日志里是自己的 wrapper |
| 写一个 attention 后端 | KV 的排法<br/>写入与读取<br/>builder<br/>三个类的声明与登记 | [最小实现](/attention-backends-layout-write-and-read.html#三自己实现一个带分页-kv-cache-的-attention)<br/>[一个后端的三个类](/attention-backends-selection-and-integration.html#三一个后端的三个类)<br/>[CUDA Graph 对后端的约束](/attention-backends-selection-and-integration.html#五cuda-graph-对后端的约束)<br/>[测试与验收](/attention-backends-selection-and-integration.html#七测试与验收) | 纯 decode、纯 prefill、混合 batch 都和连续历史上的参考实现一致<br/>块号打乱时仍一致<br/>声明的 CUDA Graph 级别和实际一致 |
| 给混合模型的线性注意力层写 prefill 与 decode 两套 kernel | 逐 token 递推的参考实现<br/>按块实现<br/>decode 一步按槽位读、更新、写回<br/>`MambaBase` 的层、注册算子与 builder | [同一个结果的三种算法](/linear-attention-and-ssm-prefill-and-decode-kernels.html#5-同一个结果的三种算法)<br/>[自己写 prefill：按块](/linear-attention-and-ssm-prefill-and-decode-kernels.html#三自己写-prefill按块)<br/>[层要实现的方法](/linear-attention-and-ssm-state-and-integration.html#2-层要实现的方法)<br/>[加一种新的这类层](/linear-attention-and-ssm-state-and-integration.html#5-加一种新的这类层要实现什么) | 按块与逐 token 对到舍入误差<br/>prefill 接 decode 与一口气算完一致<br/>单步同时比输出和写回的状态<br/>开、关 prefix caching 输出相同 |
| 加一种 MoE 专家实现 | 一个 `FusedMoEExpertsModular` 子类<br/>声明的激活格式<br/>权重转换<br/>oracle 里的登记 | [一层分成四段](/moe-layer-operators-computation-and-implementations.html#四vllm-把一层分成四段)<br/>[加一种专家实现](/moe-layer-operators-selection-and-integration.html#七接进-vllm加一种专家实现)<br/>[测试与验收](/moe-layer-operators-selection-and-integration.html#八测试与验收) | 和逐专家循环的参考实现在容忍度内一致<br/>能和至少一种 prepare/finalize 拼起来<br/>`--moe-backend` 指定时选中它 |
| 给张量并行加一种 all-reduce，或一个和 GEMM 重叠的 reduce-scatter | kernel<br/>启动时的探测与每次调用的判断（`should_*` 或 `should_run`）<br/>开关与预热<br/>门槛和它在判断链上的位置 | [自己写一个 all-reduce](/communication-operators-all-reduce-and-overlap.html#三自己写一个-all-reduce)<br/>[写一个候选](/communication-operators-all-reduce-and-overlap.html#1-写一个候选)<br/>[算完一块就发一块](/communication-operators-all-reduce-and-overlap.html#九自己写算完一块就发一块)<br/>[在 vLLM 里打开与接入](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel) | 不量化的 all-reduce 和直接相加逐位相等<br/>判断函数单独测边界<br/>融合 kernel 和「`torch.mm` + reduce-scatter」一致，补齐的行是 0 |
| 用 Triton 写一类算子的最小 GPU kernel | 选一类：低比特线性层、LoRA、分页 attention、线性注意力的 prefill 或 decode、RMSNorm 的前向与反向、FP8 线性层<br/>一页说明：一个 program 负责什么、grid 怎么开、掩码管什么、哪一步对应 CPU 参考的哪一行<br/>和 CPU 参考对拍的脚本 | [边读边解包的 W4A16 GEMM](/low-bit-linear-layer-operators.html#7-triton-版二一轮-k-循环做什么)<br/>[按组取行的 shrink 与 expand](/lora-operators.html#7-用-triton-写-gpu-版按组取行的-shrink-与-expand)<br/>[按 block_table 逐页读的 decode kernel](/attention-backends-layout-write-and-read.html#五按块表逐页读的-triton-decode-kernel)<br/>[prefill 的三个 kernel](/linear-attention-and-ssm-prefill-and-decode-kernels.html#6-triton-版三个-kernel)<br/>[decode 一步](/linear-attention-and-ssm-prefill-and-decode-kernels.html#2-写成-triton-kernel)<br/>[Triton 版的反向](/operators-with-backward.html#3-分两步加每次结果都一样)<br/>[三次矩阵乘共用一个 kernel](/low-precision-training-operators.html#4-三次矩阵乘共用一个-triton-kernel) | 用 `TRITON_INTERPRET=1` 在 CPU 上跑通<br/>覆盖边界：形状不整除块长、补齐或空的行、最后一块不满<br/>最大绝对误差在容忍度内，累加用 fp32 |
| 把一个推理算子改成能训练的，换进一个训练框架 | 函数式的前向<br/>反向<br/>保存哪些张量、多少字节<br/>是否可重放的结论<br/>换掉模型里原来那一层的配置 | [什么时候选哪种](/operators-with-backward.html#4-什么时候选哪种)<br/>[自己写反向](/operators-with-backward.html#四自己写反向)<br/>[重计算](/operators-with-backward.html#八重计算不存用时再算)<br/>[有记忆带来的麻烦](/low-precision-training-operators.html#四有记忆带来的麻烦)<br/>[接进训练框架](/operators-with-backward.html#十接进训练框架) | `gradcheck` 通过<br/>`opcheck` 通过<br/>有随机数或状态时，开、关重计算梯度一致<br/>换进模型后，第一步的损失和每个参数的梯度对得上，图上的节点名是自己的 |
| 写一个融合优化器，接进训练框架 | 按段分工的融合 kernel<br/>标好会被改写的列表的 schema<br/>`Optimizer` 子类<br/>切分规则 | [自己写融合 kernel](/fused-optimizer-operators.html#四自己写融合-kernel)<br/>[接成一个 `Optimizer`](/fused-optimizer-operators.html#五接成一个-optimizer)<br/>[接进 torchtitan](/fused-optimizer-operators.html#八把自己写的算子接进-torchtitan)<br/>[测试与验收](/fused-optimizer-operators.html#十测试与验收) | 和 `torch.optim.AdamW` 逐步比参数和状态<br/>「存、读、再走一步」和不中断的一致<br/>没有梯度的一步、溢出的一步行为相同<br/>日志和 profiler 里是自己的实现 |
| 在 FP8 训练里按 GPU 和数据选缩放方式 | 一页说明：GPU 的 SM 与 CUDA 版本、数据有没有尖峰或量级差很多的部分、选哪种 recipe<br/>换掉 delayed scaling 后去掉不再需要的特殊处理 | [四种做法对照](/low-precision-training-operators.html#4-四种做法对照)<br/>[突然变大的那一步](/low-precision-training-operators.html#2-突然变大的那一步)<br/>[大多数时候没有区别](/low-precision-training-operators.html#3-大多数时候没有区别)<br/>[有记忆的麻烦在五种 recipe 下还在不在](/low-precision-training-operators.html#3-有记忆带来的麻烦换一种-recipe-还在不在)<br/>[什么时候选哪种](/low-precision-training-operators.html#4-什么时候选哪种) | 两组输入（带尖峰、宽动态范围）上的误差对照<br/>量化后张量的类型对<br/>无状态 recipe 的 `_extra_state` 是空张量 |
| 在几种实现方式之间做选择并说出理由 | 一页说明：这个算子绑什么、最晚什么时候定、走哪条实现路线、怎样融合、选不到时怎么办 | [路线与融合办法的组合](/operator-implementation-routes.html#1-路线与融合办法的组合)<br/>[选哪种 kernel 语言](/kernel-dsl-landscape-one-gemm-nine-ways.html#十一怎么选)<br/>[开不开编译时的账](/stateless-operators-rmsnorm-activation-and-rope.html#六什么时候选哪种实现)<br/>[各套机制绑什么、什么时候选](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)<br/>[评判选择层的四个条件](/multiple-implementations-selection-and-fallback.html#四一个好的选择层要满足四条)<br/>[什么时候该静默、什么时候该报错](/multiple-implementations-selection-and-fallback.html#5-三个问题走到底) | 每个结论有读写字节数、硬件条件或源码依据<br/>说得出换一个条件（开不开编译、换一代 GPU）结论怎样变 |

Table: 与系列目标对应的动手任务

通关标准：A 组至少 10 题、B 组至少 4 题、C 组每题能说出一半以上要点，并完成两个动手任务。

## 六、下一步

本系列讨论的是 AI-Infra 引擎层里**单个算子**这一格：一类算子算什么、怎样实现、现有几种实现各怎么做、什么时候选哪种、怎样接进训练或推理引擎、接进去之后怎样确认和排障。以下方向与它紧邻，但不在范围内：

- **几百个算子作为一个整体怎么管**：算子分几层、放在哪个库、归谁，怎样保持数值一致和性能不退，怎样构建交付、准入和删除，怎样在库之间流动、兼容多家硬件，在《算子工程：从一个 kernel 到算子库生态》。它以本系列为前置；本系列只评判现有的各套选择机制，重新设计一个选择层该统一什么、该分开什么，是它的最后一篇《一个理想的算子选择层——该统一什么、该分开什么》。
- **kernel 的内层循环怎么写**：CUDA 执行模型、访存与规约、GEMM 与 Tensor Core、FlashAttention 的块内计算、量化 kernel 的解包与乘加，在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。本系列只讲每个 kernel 要求什么布局、接什么输入，不重讲内层循环。
- **量化算法本身**：GPTQ、AWQ 怎样求出量化后的整数，各种格式的精度取舍，在[《高效推理与压缩（算法侧）：解码、投机、量化与 KV》](/efficient-inference-and-compression-for-llms.html)。本系列从「checkpoint 里已经是量化好的权重」开始，只讲权重格式、布局和 kernel。
- **LoRA 的算法与多 LoRA 服务的成本**：低秩为什么够用、怎样训、adapter 文件与合并，在[《LoRA 专题：SFT 的默认微调方式，从低秩假设到多租户服务》](/lora-for-sft-from-low-rank-hypothesis-to-serving.html)。本系列从「adapter 已经训好」开始，只讲槽位、编号表和 kernel。
- **线性注意力与 SSM 的推导**：线性注意力为什么能写成递推、三种算法的成本、delta rule 的含义，在[《现代 LLM 结构（05）：长上下文的成本与结构手段》](/long-context-cost-and-structural-remedies.html)。本系列只重写实现要用到的部分。
- **调度与 KV cache 的管理**：一步跑哪些请求、块怎样分配和回收、前缀缓存、采样参数与结构化输出，在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。本系列只看调度交给算子的东西：`block_table`、`slot_mapping`、状态槽位、LoRA 的编号、本步的 token 数和采样参数。
- **训练系统**：并行策略、显存账、重计算的策略选择、checkpoint 的格式与容错，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。本系列只讲这些机制对单个算子的要求：保存什么、能不能重放、状态怎样进 `state_dict`。
- **集合通信的内部**：NCCL 的算法与通道、α-β 代价模型、RDMA，在[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。本系列只讲 all-reduce 的几种实现各接多大的消息、怎样按消息大小选，以及拆成 reduce-scatter、all-gather 后怎样和 GEMM 重叠。
- **算子系统本身的机制**：Dispatcher、`torch.library`、autograd 引擎、`torch.compile` 的各个阶段，在[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。本系列把它们当作已知，只讲一个算子在它们之上要登记什么。
- **ML 编译器的内部**：Triton 编译器怎样把块级程序变成机器码，在[《ML 编译器内部：从 SSA、MLIR 到 Triton 编译器》](/ml-compiler-internals.html)。本系列只把编译器自动融合当作一种融合办法，看它能融合什么、被什么打断。
- **整图级的部署**：把整个模型导出给 TensorRT、ONNX Runtime 这类图编译器。本系列讲的都是算子级的实现，只在[《算子的实现路线》](/operator-implementation-routes.html)划了一次边界；这个方向目前没有对应的系列。
- 本系列在整张地图上的位置（计算栈的「框架与算子库」）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)。

[^q0]: 总纲分章导读里每篇的核心问题：同一份契约的几种做法、相邻几步由谁合进一个 kernel；什么样算对、开不开编译时默认值为什么不同；写好的 kernel 怎样让 Python 调到、一行调用在各平台走到哪个方法、用什么证明没算错；低比特线性层为什么加载时就要定下 kernel、要实现哪四个方法；LoRA 线性层绑了什么、哪些加载时定哪些每步定、新 kernel 怎样经 `PunicaWrapper` 接进去；为什么换 attention 实现要整个后端一起换、kernel 怎样直接读分页的历史、启动时怎样选中一个后端、一个后端交哪三个类；prefill 和 decode 为什么各要一套 kernel、一块里的 token 怎样同时算、线性注意力层和 attention 后端差在哪、被覆盖的状态怎样回到过去；MoE 层怎样从逐专家循环变成一次启动、拆成几段靠什么对上、决定怎样拆成两次、加一种专家实现写什么；all-reduce 为什么每次调用才能定、为什么还要拆成 reduce-scatter 与 all-gather；采样的每步选择写在哪、投机解码怎样保证分布不变；推理算子变成训练算子多交哪三样、反向的五种写法；优化器的状态存在哪里、AdamW 三种实现差在哪、Muon 怎样写；delayed scaling 的状态怎样进 checkpoint、另外三种 recipe 的 scale 从哪来、什么时候选哪种、FP8 的反向怎样写；一次选择里的五个问题和评判选择层的四个条件；一次调用经过哪几站、出问题按什么顺序查。详见[第二章](#二逐篇回顾)。
[^q1]: 三步逐步物化每元素 87 字节、融成一个 kernel 7 字节、两个手写 kernel 11 字节，Python 入口三种；bf16 的容忍度 atol = 1e-3、rtol = 1.6e-2，两种舍入顺序 1.859375 对 1.8671875，不开编译时 `native` 8 个 kernel 对 `vllm_c` 1 个，默认名单不开编译 `["vllm_c", "native"]`、开编译 `["native"]`；`qkv_proj` 约 50.3 MB 对 12.6 MB，M = 8 的访存下界 15.07 µs 对 3.92 µs，M = 4096 的算力下界 208.45 µs 对 FP8 104.17 µs，九张候选表 110 个条目，H100 选 Machete、A100 和 B200 选 Marlin；LoRA 的计算量是基座的 0.60%，Triton 实现每层每步 2 次启动，rank 16 每个槽位 80 MiB；slot = 块号 × 块大小 + 块内偏移，一个块在一层里 256 KiB，H100 默认 `FLASH_ATTN`、B200 默认 `FLASHINFER`，FP8 KV cache 没有 scale 时取 1.0；Qwen3-Next 一个 GDN 层一个请求约 1.05 MiB、36 层 37.7 MiB，attention 块大小调到 576；MoE 的 17 个 prepare/finalize 类、14 项检查、369 个调优 JSON，H100 分块 FP8 只开张量并行选 `TritonExperts`；每步 65 次 all-reduce、消息 8 KiB 到 64 MiB，`GemmRsAr` 至少 128 个 token；融合采样四个排除条件，拒绝采样按 min(1, p/q) 接受；SwiGLU 每层 672、448、224 MiB；优化器状态 64.2 GB，每个参数读写 80 字节对 28 字节，默认不是 fused，Muon 每步 5 次迭代、每次三次矩阵乘；delayed scaling 的 `scale` [3]、`amax_history` [L, 3]，按块默认 1×128 与 128×128，MXFP8 每 32 个一块；RMSNorm 一次调用六站、每步 65 次归一化里 64 次用 `fused_add_rms_norm` 的候选表、18 个融合 pass 类、51 个捕获档位；选择机制三张表共十七项、四个条件、解量化兜底约 8.8 倍。详见[第一章](#一总览系列回答的问题与主线)和[第三章](#三贯穿全系列的几条线)。
[^q2]: 判断与计算、跨篇综合和面试题只能验收能否说清；动手任务还要交出能和参考实现对上的代码。A 组答对 10 题以上、B 组至少 4 题、C 组每题能说出一半以上要点，并完成两个动手任务（其中一个是训练侧的），才算掌握。再往上一级的标志是：拿到一类没讲过的算子，能先说出它绑了什么、最晚什么时候定、要多交什么。详见[通关自测](#五通关自测)。
