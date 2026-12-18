---
layout: post
series: operator-engineering
title: "算子工程（16）：系列总结与通关自测"
subtitle: "Operator Engineering: Series Recap and Final Self-Test"
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, Megatron-LM, FlashInfer, AI, AI-Infra]
catalog: true
date: 2026-09-16 20:00:00
---

十五篇正文回答了[总纲](/operator-engineering-from-kernel-to-library-ecosystem.html)提出的一个问题：**几百个算子作为一个整体怎么组织、怎么管**。四部分按算子的作用范围从小到大排开：第一部分拆开单个算子（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)、[《算子的实现路线》](/operator-implementation-routes.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)）；第二部分把一步推理与一步训练的每个算子追到来源（[《推理侧算子》](/inference-side-operators.html)、[《训练侧算子》](/training-side-operators.html)、[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)）；第三部分讲一个框架里的全部算子怎样分层、归属、选择、保证正确与性能、交付和进出（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)到[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)七篇）；第四部分看算子在库之间的流动和多硬件生态（[《算子在库之间的流动》](/operators-flowing-between-libraries.html)、[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)）。源码基线是 vLLM v0.28.0、PyTorch v2.14.0、torchtitan v0.3.0、Megatron-LM core_v0.18.0、TE v2.18、SGLang v0.5.19、FlashInfer v0.6.18，硬件默认 H100 SXM。

各篇自测考核单篇的机制，这里把十五篇连起来：先用题目练归属、排查和取舍，再用 [RMSNorm 通关任务](#rmsnorm-capstone) 验收从注册到迁移的全过程。

> **读完这十五篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

## 一、总览：系列回答的问题与主线

系列的一句话主张是：**一个算子 = 一份契约 + 多个实现 + 一层选择；契约只写一份、由框架持有，实现按负载和硬件分开、按判据放进不同的库，选择、正确、性能、交付各有一套持续的保证。**

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 结论 |
|---|---|---|---|
| [01 一个算子从需求到交付](/operator-from-requirement-to-delivery.html) | 写一个算子，除了 kernel 还要交出什么？ | 先做成 PyTorch 算子：schema、DispatchKey 上的实现、Fake 实现、测试、交付<br/>vLLM 再加一层 IR 算子，四步：设计契约、写实现并注册、测试、交付<br/>签名错在注册时失败，平台或参数不支持则不报错地回退 | `rms_norm` 四个 provider：`native`、`vllm_c`、`oink`、`aiter`<br/>bf16 容忍度 atol 1e-3、rtol 1.6e-2，界 = atol + rtol × 基准值<br/>`native_functions.yaml` 2585 个 schema 条目<br/>多一个默认参数 → `import` 时 `ValueError` |
| [02 算子的实现路线](/operator-implementation-routes.html) | 组合、编译器生成，还是手写？ | 四条路线：原语组合、编译器生成、图上替换、手写<br/>原语组合仍要求目标后端支持这些操作和数据类型<br/>不透明算子可能挡住融合 | 不开编译 `native` 8 个 kernel、36 B / 元素，`vllm_c` 1 个、4 B<br/>开编译融合 7 B，换成 `vllm_c` 11 B<br/>加残差 + RMSNorm + FP8 量化：CPU eager 追踪 16 次 ATen 调用，逐步物化按 87 B / 元素记账，单 kernel 模型为 7 B<br/>六种手写技术栈 |
| [03 算子的运行与排障](/operator-runtime-and-troubleshooting.html) | 线上这次调用跑了哪个实现？出问题先查哪里？ | 启动装表；eager 调用时选择，开编译在 lowering 时选择，复用编译结果时不再选<br/>默认表里没有某个实现，不等于它被拒绝后回退<br/>起不来先查报错；运行异常先核对执行路径 | CUDA 默认表：不开编译 `vllm_c, native`，开编译 `native`<br/>四个选择点<br/>`VLLM_LOGGING_LEVEL=DEBUG`、`selected_impls`<br/>`--ir-op-priority.rms_norm=native` 与 `--enforce-eager` 做对照，不直接归因<br/>融合 pass 13 个文件、18 个类<br/>不透明算子四项代价 |
| [04 推理侧算子](/inference-side-operators.html) | 推理算子比前向 kernel 多出什么？ | prefill 与 decode 用同一批 kernel，差在形状<br/>五类契约：预分配输出、跨步状态、低比特格式、采样、可被 CUDA Graph 捕获 | decode batch 64 的 `down_proj` 62.7 FLOP/B，prefill 2294，拐点 295<br/>读一遍权重 15.0 GB、4.48 ms<br/>slot = 块号 × 16 + 块内偏移，补齐行 -1<br/>custom all-reduce 小于 8 MiB<br/>两卡张量并行一步 65 次 all-reduce（含嵌入层）<br/>组大小 128 的 4 bit 权重每个 4.125 bit，15.0 GB → 3.87 GB |
| [05 训练侧算子](/training-side-operators.html) | 训练算子多出什么？两种做法怎样分层？ | 多出来的都是状态：保存给反向的张量、RNG 状态、优化器的矩、FP8 的 scale<br/>torchtitan 用框架层，Megatron-LM 交给 TE 与自己的融合算子 | SwiGLU 一层 672 / 448 / 224 MiB（逐元素 / `SwiGLUFunction` / FP8 保存）<br/>`rstd` 32 KiB<br/>fused AdamW 28 B / 参数，foreach 80 B<br/>TE 的 amax 历史 [1024, 3] 与 [1024, 2]<br/>模型状态 16 B / 参数，8B 模型每卡约 16.1 GB<br/>bf16 主权重里 0.0003 的更新被舍入掉 |
| [06 训练算子与推理算子的对比](/training-vs-inference-operators.html) | 训练和推理的算子是不是分开的？ | 契约统一、实现分离<br/>分叉的根源：要不要反向，M 多大、变不变 | `gate_up` 训练 2493、decode 62.9<br/>209 条 `backward` 定义、688 条求导规则<br/>vLLM 按 51 个 token 数录 CUDA Graph<br/>同一个 RMSNorm 训练一步存约 4.06 GiB 给反向，推理存 0<br/>`gate_up` 由带宽受限转算力受限的交叉点 M ≈ 322 |
| [07 算子库的分层与归属](/operator-library-layering-and-ownership.html) | 分几层、归谁、契约签在哪？ | 四层按作用范围分：厂商库、领域库、框架与编译器、引擎专属<br/>工具链与分层正交<br/>承诺签在算子契约这一层 | 发版间隔：NCCL 约 16 周、PyTorch 约 8 周、TE 约 4.5 周、FlashInfer 与引擎约 2 周<br/>NCCL 2.29.7 到 vLLM 用了 178 天<br/>Megatron-LM 120 处 `is_te_min_version`<br/>定层三问：代码在哪个 wheel、谁维护、几个使用方<br/>`==2.29.7` 与 `>=2.30.7` 无交集，pip 会换掉 torch |
| [08 算子的放置判据](/operator-placement-criteria.html) | 新算子放哪一层？ | 六条判据，状态耦合优先<br/>能拆先拆：读状态的 kernel 交出去，翻译层留下 | `reshape_and_cache_flash` 八个参数六个来自 vLLM 私有结构<br/>KV 存储类型 5 → 17 种<br/>DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 编译<br/>修复到用户：引擎 15 天、FlashInfer 35 天、PyTorch 116 天、NCCL 296 天<br/>补齐行约定 vLLM 用 -1、SGLang 用 0 号 slot |
| [09 多实现的选择与回退](/multiple-implementations-selection-and-fallback.html) | 多个实现怎样选、怎样回退？ | vLLM 四套选择机制并存，决定时间点随耦合程度<br/>好的选择层四个条件，没有一套全满足<br/>整层算子只在结构稳定、收益显著处做 | CUDA 低比特候选 8 个，H100 上 GPTQ 选中 Machete<br/>全被拒时 `ValueError`<br/>反量化兜底 1.07 ms → 9.4 ms<br/>`FusedMoEFactory` 48 个参数<br/>`VLLM_DISABLED_KERNELS` 逗号后带空格不生效、不报错<br/>同一模型不同层可选到不同 kernel |
| [10 数值契约与训推一致](/numerical-contracts-and-train-inference-consistency.html) | 对不上，是不是 bug？ | 根源是浮点加法不满足结合律<br/>三种不一致：同实现随 batch、不同实现、精度格式<br/>一致性四级，每升一级用性能换 | bf16 默认 atol 1e-3、rtol 1.6e-2；`rms_norm` 的 float16 放宽到 atol 1e-2<br/>`rms_norm` kernel 线程上限 1024 或 256（hidden 4096、bf16 时实际 512 或 256 个线程）<br/>Hopper 上 1 KiB cuBLASLt workspace 关 split-K<br/>逐位相同慢 2.4 到 2.9 倍<br/>fp32 `log_softmax` 拿 fp32 参考比，正确的 kernel 也有 39 万个元素判失败 |
| [11 调优配置与性能回归](/tuning-configs-and-performance-regression.html) | 线上是不是最快？会不会悄悄变慢？ | 调优配置是 kernel 的一部分却分开存放<br/>缺了只打一条警告，kernel 改了旧配置照样加载<br/>四种选择策略，回归体系要人看 | 330 个 JSON、30 种 GPU 型号<br/>18 个 batch × 1920 个组合<br/>61 个文件带 `triton_version` 却被丢掉<br/>9 个文件名拼不出<br/>M = 16 时 1120 个程序块、896 个有活，每块 25% 是真 token<br/>`fused_moe_kernel` 被改过 33 次 |
| [12 依赖、构建与交付](/dependencies-build-and-delivery.html) | 一个 kernel 改动怎样到达用户的 GPU？ | 三类交付物、三种接入方式、三层 ABI<br/>JIT 与 AOT 不是二选一<br/>架构列表决定体积 | 8 个 `external_projects`：5 个自己组织、3 个钉上游<br/>vLLM 钉 0.6.16.post3，SGLang 钉 0.6.18<br/>wheel 299.9 MiB，CI 卡 500 MiB<br/>升 FlashInfer 改四处<br/>每个架构的 SASS 平均 5.2 MiB；FA2 只编 8.0<br/>两处 `.so` 导入失败被 `contextlib.suppress` 吞掉 |
| [13 算子的准入与生命周期](/operator-admission-and-lifecycle.html) | 新算子过哪些关口，什么时候删？ | 提议 → 实验 → 默认 → 弃用 → 删除<br/>正确性由 CI 签字，性能靠人<br/>删除沿引用链倒着拆 | PyTorch `core` 193 个条目、164 个算子<br/>四道自动检查<br/>弃用三段：标弃用、默认关、再删<br/>PagedAttention 2026-07-02 删除<br/>`gptq_marlin_24`：2024-05 准入，v0.14 默认报错，v0.16.0 删除<br/>`torch.cholesky`：v1.9 弃用，v2.14.0 删除 |
| [14 算子在库之间的流动](/operators-flowing-between-libraries.html) | 什么时候下沉，什么时候拿回来？ | 下沉三步：库里有、引擎切过去、引擎删掉自己的<br/>拿回四种程度：钉上游、维护分支、打补丁、移植<br/>跨引擎复用时 kernel 一份、接入代码两份 | 融合 all-reduce + RMSNorm 从接入到默认 215 天<br/>FlashAttention 分支一年改 32 次钉的提交、88 个独有提交<br/>torchtitan 换 `nn.RMSNorm` 损失约 1.1%<br/>FlashInfer 融合工作区每卡约 512 MiB；H100 两卡上限 8192 token，正好等于默认 `max_num_batched_tokens`<br/>迁移五步：接口适配、双实现对拍、切换开关、删旧实现 |
| [15 多硬件生态的形态与兼容](/multi-hardware-ecosystems-and-compatibility.html) | 新卡的工作落在哪层？怎样同时兼容几种生态？ | 一份契约 + 开放的登记簿 + 平台给的默认选择<br/>attention 没有参考实现，必须由平台提供<br/>CPU 回退是数量级代价 | `PrivateUse1` 最小 12 个算子<br/>低比特 9 种格式、95 个条目、71 个类<br/>8192 token 时 RMSNorm 全退 CPU 每步约 1.1 s<br/>PyTorch v2.14.0 的 hipify 映射五张表共 3404 条<br/>`register_linear_kernel` 只认 7 种类型，9 张候选表里 FP8 分块等 2 张插件进不去 |

Table: 十五篇的核心问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、逐篇回顾](#二逐篇回顾) | 每篇的核心问题（照抄总纲的分章导读）、结论、必记、常见误解 |
| [三、贯穿全系列的几条线](#三贯穿全系列的几条线) | 总纲的三条线索：锚点线、RMSNorm 线、判据线，以及概念表 |
| [四、常见误区](#四常见误区) | 常见误区与事实 |
| [五、通关自测](#五通关自测) | A 判断与计算 10 题、B 跨篇综合 3 题、C 面试题 8 题、D RMSNorm 通关任务、E 掌握判据 |
| [六、下一步](#六下一步) | 相邻但没讲的主题，以及本系列在地图上的位置 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 一个算子从需求到交付

**核心问题**：写一个算子，除了 kernel 还要交出什么？给 vLLM v0.28.0 加一个 RMSNorm 算子，要交出哪几样东西、各写在哪个文件里？一个新 provider 的签名比参考实现多了一个带默认值的参数，会在什么时候、以什么方式失败？

**结论**：四样，按开发顺序：契约（`vllm/ir/ops/layernorm.py` 里用 `@register_op` 注册的参考实现，连同容忍度和输入生成器）、实现（`vllm/kernels/` 下用 `register_impl` 注册的 provider，手写 kernel 另有 `csrc/libtorch_stable/` 下的源码）、测试（`tests/kernels/ir/test_layernorm.py`，每个 provider 自动和参考实现比对）、交付（`torch_bindings.cpp` 里的 `STABLE_TORCH_LIBRARY` 注册和编进 wheel 的 `_C_stable_libtorch`）。签名多一个参数的 provider 在 `import` 时就失败：`IrOpImpl` 用 `infer_schema` 推出 schema，与参考实现逐字比较，不同就抛 `ValueError`，错误信息并排打印两份 schema。

**必记**：

- 两层：PyTorch 算子（`_C::rms_norm`：schema、`CUDA` 键上的实现、只返回 `None` 的 Fake 路径、`opcheck`、`.so`）各推理引擎通用；一个 DispatchKey 只挂一个实现，所以 vLLM 在上面加 IR 算子，SGLang 在模型层的 `BaseFusedOp` 里选（外层 backend 优先级加平台方法）。IR 算子挂在 `CompositeExplicitAutograd` 上，过了 AOTAutograd 仍是一个节点；换用 `CompositeImplicitAutograd`，AOTAutograd 就会展开里面的原语。
- 一次调用穿过三层：`CustomOp`（构造时按配置和平台选方法）→ IR 算子（`IrOp.dispatch` 按优先级表和参数选 provider）→ PyTorch Dispatcher（按 DispatchKey 选函数）。不开编译时 torch wrap 默认关，IR 层直接进 `_inner_call`；`CompositeExplicitAutograd` 只在开编译时起作用。
- 契约 = 可执行的参考语义（在 fp32 里算平方均值的那段 Python）、由签名推出的 schema、按数据类型的容忍度、输入生成器；参考实现同时是语义定义、`native` provider 和 Fake 实现。
- 「算对」= 每个元素与参考实现的差不超过 atol + rtol × 基准值；atol 是固定的差，rtol 是比例。bf16 是 1e-3 和 1.6e-2，在 1.86 附近允许上下各 3 格；两种乘法顺序差一格，算对。
- `supported` 管平台、注册时算一次；`supports_args` 管参数、每次选择时求值，只能看形状和数据类型这类元数据。
- 一个新 provider 依次过四关：注册（签名不符抛 `ValueError`）、装表（`supported` 为假被去掉，不报错）、选择（`supports_args` 为假轮到下一个，不报错）、测试。
- `test_impls` 对每个 `supported` 为真的 provider 做四项比对，H100 上 180 组；`opcheck` 是另一个用例。
- PyTorch 的契约最重（求导规则、为反向多返回的 `rstd`），选择最薄；推理引擎的选择最厚。

**常见误解**：「算子 = kernel」——kernel 只是「写实现」一步里的一部分，没有契约就没法判断新实现对不对。另一个：「provider 多一个参数，调用时才出错」——`import` 时就抛 `ValueError`。

原文：[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)。

### 2. 算子的实现路线

**核心问题**：一个算子该写成原语组合交给编译器，还是手写一个 kernel？同一个 RMSNorm，vLLM 开 Inductor 时默认用参考实现，不开时默认用手写 kernel，为什么？一个算子团队应该押注哪几种 kernel 技术栈？

**结论**：四条路线（原语组合、编译器生成、图上按模式替换、直接手写）不互斥，同一张图里各段可以走不同的路线；选哪条要放到整张图上算。以下字节数按主体张量单次读写计。不开编译时没有融合可做，`native` 是 8 个 kernel、每元素 36 字节，`vllm_c` 是 1 个 kernel、4 字节，所以默认表是 `["vllm_c", "native"]`。开编译时，参考实现的原语被换进图，Inductor 把加残差、RMSNorm 和后面的量化融成一个 kernel（7 字节）；换成 `vllm_c` 则是不透明的外部调用，Inductor 对非 Triton 的外部节点一律不融，整段变成两个 kernel、11 字节，所以默认表是 `["native"]`。例外是块量化 FP8 权重：H100 上手写的分组量化更快，vLLM 自动打开 `quant_fp8`，由 `RMSNormQuantFusionPass` 把断开的融合接回去。技术栈按场景分层押注并控制数量：GEMM、attention 主路径用 CUTLASS / CuTe 系，大量融合算子先交给编译器、做不了再用 Triton 一类块级语言，其他硬件用厂商语言，TileLang、Helion 先在少数算子上试；每多一种就多一套构建或 JIT 预热、测试、调优配置和人才成本。

**必记**：

- 8192 × 4096 的「加残差 + RMSNorm + 静态 FP8 量化」：不开编译 352 MiB，开编译默认 224 MiB（均按主体张量单次读写计）；按峰值带宽估算约 110 µs 和 70 µs。
- vLLM v0.28.0 用到六种手写技术栈：CUDA C++、CUTLASS / CuTe、CuTe DSL、Triton、TileLang、Helion（Helion 的 kernel 只在测试里调用）。

**常见误解**：「手写 kernel 一定比编译器生成的快」——只在单独跑时成立，开编译时它挡住融合，按主体张量单次读写模型，整段反而多搬 4 字节 / 元素。

原文：[《算子的实现路线》](/operator-implementation-routes.html)。

### 3. 算子的运行与排障

**核心问题**：线上这一次调用到底跑了哪个实现？vLLM v0.28.0 里一次 RMSNorm 调用，从模型代码到 CUDA kernel 依次经过哪几站？线上的 RMSNorm 结果不对或者变慢了，按什么顺序查？

**结论**：不开编译时依次经过：模型层的 `RMSNorm`（一个 `CustomOp`，构造时选定 `forward_cuda`）→ 批不变检查，不开就调 `forward_native` → IR 算子 `ir.ops.rms_norm` → `IrOp.dispatch` 按优先级表 `["vllm_c", "native"]` 和 `supports_args` 选出 `vllm_c` → `torch.ops._C.rms_norm`，这里才第一次经过 PyTorch 的 Dispatcher → CUDA kernel。开编译（默认）时，`VllmIRLoweringPass` 在编译时用 Fake 张量调用同一个 `dispatch`，选中 `native`，换成一串原语交给 Inductor 融合。起不来先查启动报错；运行后异常先核对执行路径，再用固定输入和优先级的对照缩小范围。

**必记**：

- 不开编译时一次调用上有四个选择点：`CustomOp` 选方法、批不变开关、`IrOp.dispatch`、PyTorch Dispatcher；按可配置策略选的只有 `IrOp.dispatch`。
- 装表时过滤掉平台不支持的，并保证表尾是一个什么都接的实现，所以选择不会落空；部署者把 `native` 写在前面，后面的 provider 都被截掉。
- 三种机制分层：整层是 `PluggableLayer`（v0.28.0 有 21 个），一个算子一个类是 `CustomOp`（42 个，构造时按平台选定 `forward_*`），同一平台多个实现按优先级表选是 IR 算子（只有 `rms_norm`、`fused_add_rms_norm` 两个）。`RMSNorm.forward_cuda` 转调 `forward_native`，把选择交给 IR 层。
- `torch.compile` 里 vLLM 插手三处：Dynamo 之后在 `VllmBackend` 里切图；Inductor 的 pre-grad 钩子；AOTAutograd 之后的 post-grad 钩子（`PostGradPassManager`，融合 pass 和 lowering pass 都在这里），之后 Inductor 才降成循环、生成代码。
- 开编译时，vLLM 的 lowering pass 挂在 Inductor 后端的 post-grad hook；`supports_args` 在编译时拿到的是 Fake 张量，读不到数值。
- 优先级表和 provider 源文件的哈希都进编译缓存键。
- `vllm/compilation/passes/fusion/` 下 13 个文件、18 个 pass 类，7 个只在 ROCm 上用；补的是三类 Inductor 做不到的融合：不透明的手写算子、通信、引擎私有状态。H100 单卡 bf16 默认一个都不开，两卡只多开 `AllReduceFusionPass`。
- 不透明算子的四项代价：融合断开、要写 Fake 实现、原地修改要绕函数化、选择结果固化进编译产物。
- 默认 `FULL_AND_PIECEWISE` 在 attention 处切图，切分在 Inductor 编译之前，融合只能在段内做；超过 512 个 token 的 batch 不用 CUDA Graph。
- 四类症状各修在一层：起不来修交付或 provider 的签名；选错或回退修配置或 `supports_args`；数值超出容忍度修 kernel；变慢先看是不是回退到了 `native` 或手写 kernel 挡住了融合。

**常见误解**：「DispatchKey 能选出最快的实现」——它只按张量身份选，一个键上只能挂一个实现，「这次用哪个」要另一层按策略选。另一个：「provider 注册上了就会被用到」——它可能不在优先级表里、被 `native` 截断，或者线上的参数它不接，这些都不报错。再一个：「融合 pass 和优先级表是一回事」——融合 pass 在 lowering 之前匹配 IR 节点，只在 CustomOp 打开或优先级表首项不是 `native` 时打开。

原文：[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)。

### 4. 推理侧算子

**核心问题**：推理算子比「一个前向 kernel」多出什么？一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？推理算子比前向 kernel 多出的五类契约，各是为了什么？

**结论**：GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 64 时 `down_proj`（K = 14336、N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要固定 kernel、参数、地址和形状：纯 decode 按请求数补齐后录整张图，含 prefill 的 batch 在 512 个 token 以内分段捕获、KV 写入与 attention 留在图外，超过 512 不用图。五类契约各对应推理的一个特点：输出预分配，让调用者决定输出放在哪、地址在重放时不变；跨步的持久状态（原地写 KV cache），不重算已处理 token 的 K、V；低比特权重格式，在带宽受限的 decode 上少读字节；采样，「对」按分布定义；可被 CUDA Graph 捕获，省掉 decode 每步三百多次 kernel 启动的 CPU 开销。

**必记**：

- 算子（operator / op）定义操作的契约，图节点是一次调用，GPU kernel 是设备上执行的函数。一步推理的 kernel 可以来自 cuBLAS、Inductor 生成的 Triton、vLLM 自己的 kernel、vLLM 维护的 FlashAttention 分支和 FlashInfer。
- 全部投影读一遍 15.0 GB 权重至少 4.48 ms；4 bit 权重降到约 1.12 ms（不计 scale）；越过拐点要 M 在 319 到 345 之间。
- H100 上 prefill 与 decode 是同一次 `flash_attn_varlen_func`，差在 `cu_seqlens_q`、`seqused_k`、`block_table`；decode attention 的算术强度 = 4，与 batch 无关。
- slot = `block_table[req, pos // 16]` × 16 + `pos % 16`，补齐行写 -1、`reshape_and_cache_flash` 见 -1 跳过。
- 两卡 all-reduce：decode 512 KiB、8K prefill 64 MiB；开编译时都融进 FlashInfer 的 `allreduce_fusion`（上限 64 MiB = 8192 token）；不开编译时 custom all-reduce（小于 8 MiB）→ 对称内存（不超过 64 MiB）→ NCCL。

**常见误解**：「prefill 与 decode 用的是两套 kernel」——用的是同一批 kernel，差在形状，唯一不同的选择是 CUDA Graph。另一个：「logits 对每个 token 都算」——只对每个请求的最后一个 token 算，prefill 步 `lm_head` 的 M 是请求数。

原文：[《推理侧算子》](/inference-side-operators.html)。

### 5. 训练侧算子

**核心问题**：训练算子比「一个前向 kernel」多出什么，两种做法的分层有什么不同？Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节？换成 FP8 保存省多少，代价是什么？PyTorch 原生与 Megatron-LM + TE 两种做法，各把算子放在哪一层？

**结论**：训练算子多出来的都是状态：反向要用的前向张量、重计算要用的随机数状态活到本步反向，优化器的矩和 FP8 的 scale 跨迭代、随 checkpoint 跨任务。Megatron-LM 的 `SwiGLUFunction` 保存 `linear_fc1` 的输出 [8192, 28672]，bf16 一层 448 MiB、32 层 14 GiB；`fp8_input_store` 以 float8_e4m3fn 保存，224 MiB 一层、32 层省 7 GiB。代价：转换不带 scale，绝对值超过 448 的饱和、很小的值变 0，反向的输入与梯度带误差（前向输出不受影响）；前向、反向各多一次约 0.21 ms 的转换；反向转回 bf16 时临时多出 448 MiB。torchtitan 几乎全部用框架与编译器这一层（`_fused_rms_norm`、cuBLAS、FlexAttention 加 Inductor、ATen 的激活与损失、fused AdamW）；Megatron-LM 把归一化加投影（`TELayerNormColumnParallelLinear`，两处 RMSNorm 都并进后面的线性层）、attention 交给 TE，SwiGLU 与交叉熵用自己的融合算子，优化器依次尝试 TE、Apex、PyTorch。两边通信都经 `torch.distributed` 调 NCCL。

**必记**：

- 逐元素写法存三个 [8192, 14336]，672 MiB 一层；32 层 21 / 14 / 7 GiB 对应逐元素 / `SwiGLUFunction` / FP8 保存。
- `derivatives.yaml` 688 条求导规则，公式引用了什么就保存什么；`_fused_rms_norm` 为此多返回 32 KiB 的 `rstd`。
- 同一份保存的张量有三种省法：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）；Megatron 不允许卸载与重计算同时打开。
- 重计算要求能重放：随机算子从 [RNG](# "tip: random number generator，随机数生成器。") tracker 取随机数，FP8 要暂存第一遍的 scale。
- 优化器退到 PyTorch 时是 foreach（80 B / 参数，fused 是 28 B），`--use-precision-aware-optimizer` 抛 `RuntimeError`。
- TE delayed scaling 的状态每个线性层前向 [1024, 3]、反向 [1024, 2]，经 `get_extra_state` 进 checkpoint；丢了它，恢复后第一步用 scale 1。

**常见误解**：「Megatron 用了 `torch.compile` 生成的 kernel，所以 SwiGLU 属于框架层」——定义由 Megatron 维护、随它发版，属于引擎专属层，生成方式只是工具链。另一个：「FP8 保存只省显存、没有代价」——它没有 scale，饱和与下溢会进梯度。

原文：[《训练侧算子》](/training-side-operators.html)。

### 6. 训练算子与推理算子的对比

**核心问题**：训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？

**结论**：契约统一、实现分离。共享的是契约与下层：同一套 schema 与数学语义（2585 条定义，训练多出 209 条名字带 `backward` 的定义和 688 条求导规则），用 PyTorch 原语写的参考实现，`F.linear` → cuBLAS，FlashAttention 一族与 FlexAttention，NCCL。分叉的是 kernel，根源有两个：要不要反向，决定契约形式（返回新张量还是预分配输出）、保存什么、融合和验收；M 多大、变不变，决定屋顶模型上的位置（`gate_up` 训练 2493、decode 62.9，拐点 295，相差 40 倍）、访存方式、CUDA Graph 的用法和精度格式。组织上契约、参考实现与测试共用一套，kernel 按负载分组。

**必记**：

- 同一个 SwiGLU：Megatron 的 `SwiGLUFunction` 返回新张量、存 448 MiB 到反向；vLLM 的 `silu_and_mul(Tensor! result, Tensor input) -> ()` 由调用者分配输出、什么都不存。
- 训练的 dgrad、wgrad 与前向用同样三个维度，算术强度都是 2493，一层投影是前向的 3 倍计算量且全部算力受限；attention 训练约 3277（按最少读写量算）、decode 4。
- 瓶颈相反：训练靠 FP8 Tensor Core 提算力，靠融合、FP8 保存、重计算省显存；decode 靠低比特少读字节，靠攒 batch、CUDA Graph、split-KV 补利用率。
- CUDA Graph 两边都用：torchtitan 默认把前向 + 反向录成一张、形状变了抛 `ValueError`；vLLM 按 51 个 token 数各录一张并补齐。
- 确定性是两种问题：训练要两次运行相同（难点在反向），推理要批不变（难点在 split-K、split-KV）。

**常见误解**：「训练和推理的算子是两套，应该各管各的」——契约也分两套，训推不一致就没有基准可比。另一个：「kernel 只留一套最省事」——瓶颈相反，一套 kernel 两边都不最优。

原文：[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

### 7. 算子库的分层与归属

**核心问题**：算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？两个锚点表里的每一格，分别属于哪一层、由谁维护？框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？

**结论**：四层按作用范围从大到小：硬件厂商库（cuBLAS、cuDNN、NCCL，NVIDIA 维护，NCCL 约 16 周一个小版本）、独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE，FlashInfer 约 2 周、TE 约 4.5 周）、框架与编译器（ATen、SDPA、FlexAttention、Inductor，PyTorch 约 8 周）、引擎专属（vLLM 的 `csrc`、SGLang 的 kernel 包、Megatron-LM 的 `fusions`，随引擎约 2 周）。推理表（H100、默认 `-O2`、TP=2）：投影的 cuBLAS 与 logits 汇集的 NCCL 在厂商库；attention 的 FlashAttention 分支、FlashInfer 的 all-reduce + 加残差 + RMSNorm 融合 kernel 与采样在领域库；Inductor 生成的 RoPE 与 SiluAndMul 在框架层；`reshape_and_cache_flash` 在引擎专属。训练表：torchtitan 的归一化、attention、激活、损失、优化器在框架层，投影与通信在厂商层；Megatron-LM 的归一化加投影、attention、优化器前两级在领域库，`swiglu` 与交叉熵在引擎专属层。性能承诺写在算子契约这一层，由框架持有：schema、PyTorch 原生的参考实现、容忍度、真实模型的形状集合，加指定硬件、性能基线与退化阈值，由测试与回归体系自动验收。

**必记**：

- 分层看维护者、发版单位、作用范围，不看技术栈；依赖只指向作用范围更大的层；CUTLASS 每层都用、各钉各的，运行期消费的 `nvidia-cutlass-dsl` 一个环境只能一个版本。
- 归属按调用点和配置说：H100 上 TP=2 且融合 pass 启用、编译区间上界不超过融合上限时，有 64 处带残差与 1 处无残差的 FlashInfer 融合候选；TP=1 由 Inductor 生成，`--enforce-eager` 则默认用 vLLM 自己的 kernel。
- NCCL 2.29.7（2026-02-27）经 PyTorch 2.13.0（隔 126 天）、vLLM v0.28.0（再隔 52 天）两次钉版本，到用户手里已发布 178 天。
- 层间契约四种形式：精确的 wheel 版本、版本范围加运行时探测、C ABI（pynccl）、算子 schema 与 Python API。
- `benchmark_rmsnorm.py` 有三层实现对比和 40 组形状，但缺硬件约定、阈值，不进 CI，还不是承诺。

**常见误解**：「用 Triton 写的就属于编译器层」——层由谁维护定义决定。另一个：「领域库可以自己声明 NCCL 下限」——`torch` 的 wheel 把 NCCL 钉死，再加下限会让依赖无解，只能在运行时探测。

原文：[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。

### 8. 算子的放置判据

**核心问题**：一个新写的高性能算子，应该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商？`reshape_and_cache` 为什么留在 vLLM 里，而 FP8 block GEMM 可以交给 DeepGEMM？用六条判据逐条说明。

**结论**：先看与引擎私有状态的耦合：把 schema 的每个参数追到产出它的地方，有拆不出的私有状态就留在引擎。没有私有状态，或能拆出无状态核心的，再看：契约还在变的先在引擎里迭代；契约稳定、编译器生成就够快的交给框架与编译器；只有一个引擎需要的留在引擎；多个框架需要的进领域库；多年不变的行业标准原语进厂商库。六条逐条对照：状态耦合，`reshape_and_cache_flash` 八个参数六个来自 vLLM 私有结构，DeepGEMM `fp8_gemm_nt` 只有激活、权重、各自的 scale 和输出；跨框架复用，KV 写入只有 vLLM 用，DeepGEMM 被 vLLM、SGLang 和 FlashInfer 的 MoE 专家并行后端调用；算法收敛，KV 存储类型从 v0.10.0 的 5 种变成 v0.28.0 的 17 种，FP8 块量化固定为 1 × 128 激活分组、128 × 128 权重分块；硬件亲和，KV 写入是带宽受限的拷贝，DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 分别编译；发版节奏，KV 写入随 vLLM 两周一版，FP8 GEMM 按提交钉上游即可；维护归属，KV 格式的不变量只有 vLLM 能测，DeepGEMM 由 DeepSeek 维护。交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。

**必记**：

- 判据冲突时以状态耦合为准：私有格式跨层的接口代价最高，格式由写它的算子定义（vLLM 用 -1、SGLang 用预留的 0 号 slot），不变量只有引擎能测。
- 能拆先拆：读状态的 kernel 交给领域库、引擎写翻译层（`block_table` → FlashInfer 的 [CSR](# "tip: compressed sparse row，压缩稀疏行格式：用 indptr、indices 两个数组表示每行有哪些元素。FlashInfer 用它表示每个请求占哪些 KV 块。") 三数组）；状态在初始化时传一次也是拆法（融合 all-reduce 的工作区接收进程组）。
- 七个算子的结论：KV 写入、custom all-reduce 留在引擎；FP8 块量化 GEMM、decode attention 进领域库；RMSNorm 交给框架与编译器；MoE 框架在引擎、专家 GEMM 在领域库；采样 kernel 在领域库、请求状态与回退在引擎。
- 放错层的代价不对称：太高是复制（SGLang 的 custom all-reduce 改编自 vLLM v0.8.2，MoE 配置 330 对 370 个），可以事后下沉；有状态的算子放太低，格式由两个仓库共同拥有，很难收回。

**常见误解**：「硬件亲和度高就该放进厂商库」——custom all-reduce 亲和度很高，仍因状态耦合留在引擎。另一个：「FlashInfer 有 `append_paged_kv_cache`，KV 写入就该用它」——用它就要改用 FlashInfer 定义的格式，两个引擎都不用。

原文：[《算子的放置判据》](/operator-placement-criteria.html)。

### 9. 多实现的选择与回退

**核心问题**：同一个算子在同一块卡上有好几个来源的实现，这些实现怎样组织、怎样选、怎样回退？vLLM 的低比特线性层在 CUDA 上有 8 个候选，一个 W4A16、group size 128 的层是怎样选到实现的，全都不能做时会发生什么？整层大算子什么时候值得做？

**结论**：vLLM 里四套选择机制并存：`CustomOp` 按平台选整层的 forward（四十多个层类），低比特线性层按每平台一张有序表选第一个 `can_implement` 的，IR 算子按可配置的优先级与 `supports_args` 选 provider，attention 后端全部求值后取优先级最高的；牵动权重或 KV cache 布局的只能在构造时选一次，无状态的可以推迟到编译期或逐次选。W4A16 的层先被装成 `MPLinearLayerConfig`；设了 `--linear-backend` 先过滤候选表；`choose_mp_linear_kernel` 沿八个候选依次跳过 `VLLM_DISABLED_KERNELS` 里的、`get_min_capability()` 高于当前 GPU 的，再调 `can_implement`，第一个为真的胜出。H100 上 Llama-3-8B GPTQ 的 `qkv_proj` 先被 `CutlassW4A8LinearKernel` 拒绝（要求 FP8 激活），再被 `MacheteLinearKernel` 接受，权重随即重排成 Machete 的布局。全都不能做时把每个候选的拒绝理由拼成一条消息抛 `ValueError`，CUDA 表里没有参考实现兜底。整层算子只在结构稳定且收益显著的地方做（MoE 层，经不透明的 `moe_forward` 调用）；代价是接口随模型变体膨胀（`FusedMoEFactory` 48 个参数）、编译器看不见内部、每个后端要实现整层；其他地方以原语和复合算子为主，Qwen3 加 QK-Norm 只靠 `QKNormRoPEFusionPass`，不用重写算子。

**必记**：

- 好的选择层四个条件：有序候选（平台给默认、部署者可覆盖）、实现自己声明能力、表尾有必定成功的实现、选择结果可解释可观测。IR 优先级表满足前三条，attention 后端可观测性最好，没有一套四条全满足。
- 回退越细、越频繁、越属于正常工况，越该静默并留计数；越粗、越一次性、越违背部署者意图，越该报错；显式指定的 attention 后端不可用直接报错。
- W4A16 若用反量化兜底，Llama-3-8B 线性层每个 decode 步的权重访存下限从约 1.07 ms 变成约 9.4 ms（约 8.8 倍）。
- 越层写法有三处：模型代码（`gpt_oss.py` 的 `if current_platform.is_rocm()`）、kernel 的 launch 函数（`cutlass_scaled_mm` 按 SM 版本分支）、环境变量（16 个 `VLLM_ROCM_USE_AITER*`）。

**常见误解**：「选择失败会自动退到一个慢但能用的实现」——低比特线性层在 CUDA 上没有兜底，直接报错。另一个：「排在表里就可能被选中」——NVFP4 表在 CUDA 上把恒为真的模拟实现排在 Humming 前面，Humming 自动选择时永远轮不到。

原文：[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)。

### 10. 数值契约与训推一致

**核心问题**：推理结果和训练结果对不上，什么时候是 bug、什么时候是可以接受的误差？同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？vLLM 的批不变模式在 Hopper 上为什么不替换 `aten::mm`、只关掉 split-K，在 Ampere 上却要替换整个 GEMM？

**结论**：根源是浮点加法不满足结合律，换一种分段求和结果就不同，没有哪个「更对」。判别按三种来源依次排除：先固定 batch 组成（或打开批不变模式），再确认精度格式相同，剩下的是实现不同；各自和高精度参考比都在容忍度内就是规约顺序的噪声，超出的一边有 bug。同一请求单独跑与成批跑输出不同，默认配置下不是 bug：`rms_norm` 按 token 数把线程上限定为 1024 或 256（hidden 4096、bf16 时实际是 512 或 256 个线程），Triton attention 在请求少、全是 decode 时把 KV 切成 16 段，cuBLAS 按形状选 split-K，末位不同时贪心解码的 argmax 会翻转；vLLM 的 `test_logprobs_without_batch_invariance_should_fail` 要求出现这种差异。打开 `VLLM_BATCH_INVARIANT=1` 后仍不同才是 bug。vLLM 的源码注释认为 Hopper、Blackwell 上批相关差异的唯一来源是 split-K，所以只把 cuBLASLt workspace 设成 1 KiB、`CUBLAS_WORKSPACE_CONFIG` 设成 `:16:8` 并关掉低精度规约；Ampere 上不能只靠 cuBLASLt 保证，所以把 `mm`、`addmm`、`matmul`、`linear` 换成 Triton 的 persistent matmul。两种情况都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`；非量化线性层和 LM head 在所有 CUDA 架构上都直接用 Triton 的 persistent matmul。

**必记**：

- 容忍度默认表：float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 1.6e-2，float8_e4m3fn 1e-1；`rms_norm` 在 float16 上放宽到 atol 1e-2、rtol 2e-3，理由（32768×16384 这类大形状上规约的舍入累积）写在同一个契约文件里。
- 三种不一致：同实现随 batch 组成、不同实现之间（训练器与推理引擎）、精度格式（FP8 对 bf16 的误差有方向，批不变模式管不了，只能用分布级指标验收）。
- dense 模型上训推之间规约顺序带来的逐 token logprob 差在 1e-4 到 1e-3；逐位相同需要两边逐算子用同一个 kernel（TitanRL 的做法），计算慢 2.4 到 2.9 倍。
- 一致性四级：跨实现逐位相同、同实现批不变、容忍度内、分布一致；框架默认只承诺容忍度级，要哪一级由结果的使用者决定，每一级都要落成一个会失败的检查。

**常见误解**：「批不变就是确定性」——批不变更强：确定性只要求同一输入跑两次相同。另一个：「两边都开了批不变，训推就逐位一致」——两边的 kernel 仍不同，规约顺序本来就不同。

原文：[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 11. 调优配置与性能回归

**核心问题**：怎样保证线上选到的是最快且正确的实现，并且下个版本不会悄悄变慢？一个新 GPU 型号上线，MoE 层没有对应的调优文件，会发生什么、怎样发现？

**结论**：结果仍然正确，性能可能变差，几乎没有人会注意到。`get_config_file_name` 按（专家数、中间维度、GPU 型号、量化方式、块形状）拼出的文件名在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里都找不到时，`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal!」的 `warning_once`，改用 `get_default_config` 按 M 和专家数的阈值算分块；没有指标、没有异常，发现靠读启动日志或在这块卡上跑基准对比，修复是跑 `benchmark_moe.py --tune`。更隐蔽的是反过来：配置文件里没有 kernel 的版本，kernel 改了旧配置照样加载，连警告都没有。保证「一直快」靠选择策略的取舍加一套回归体系，而 vLLM 的两层基准都要手动运行，比较脚本不判失败。

**必记**：

- 330 个 JSON 覆盖 30 种 GPU 型号；键是 batch 大小，取离 M 最近的键（等距取先遇到的）；文件名里没有隐藏维度、top-k 和 kernel 版本。
- 生成：18 个 batch 大小各测 1920 个组合，共 34560 次带 JIT 编译的测量，必须在目标卡上跑。
- 61 个文件带 `triton_version`，加载时被丢掉；Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 改了 30 次；swap-AB 由旧配置的分块值决定开不开；9 个文件名加载器永远拼不出。
- 四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune；只有在线 autotune 把 kernel 源码哈希放进缓存键，过期能被识别。
- 退化定位顺序：后端 → 调优文件命中 → kernel 层对比 → 用 `VLLM_TUNED_CONFIG_FOLDER` 换配置复原。kernel 基准计时 100 次图重放，每次 10 次调用；引擎基准的均值差若明显超过估计波动，先独立复测，再对照可接受的退化比例。

**常见误解**：「CI 会拦住性能退化」——MoE 的 CI 只比数值，性能基准手动触发、只给比值。另一个：「改了 kernel，旧调优配置会失效」——离线调优表的键里没有 kernel 信息。

原文：[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。

### 12. 依赖、构建与交付

**核心问题**：一个 kernel 改动从合入到用户能用，中间要经过什么？vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？引入一个外部算子库时，按 commit 构建、pip 钉版本、运行时接入三种方式各适合什么情况？

**结论**：一个外部 kernel 到达用户的 GPU 要过三道关：版本钉在哪里，二进制在什么时候编出来，编出来的二进制和用户机器上的 Python、PyTorch、CUDA、GPU 架构对不对得上。两个引擎的 PyPI 元数据各写一个 `==`（vLLM 0.28.0 是 `flashinfer-python==0.6.16.post3`，SGLang 0.5.19 是 `==0.6.18`），pip 无解，两者不能装进同一个环境；0.6.17、0.6.18 的修复只有 SGLang 的用户拿到；JIT 缓存路径带版本号，两边各编各的；FlashInfer 改了接口，vLLM 只探测能力、不查版本，要到下次改钉版本才发现。三种接入方式：按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改代码、要统一编译设置与架构列表、或上游没有可用发布的库，构建、体积、ABI 都算在引擎头上；pip 钉版本适合接口稳定、自己发版并负责预编译的库，只能跟上游节奏、一个环境一个版本；运行时接入（vLLM 插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载）适合只有部分部署需要的实现，引擎不必发版，兼容性交给部署者，出错时只表现为能力探测失败、静默回退。

**必记**：

- 交付物三类：编进 wheel 的（vLLM 0.28.0 的 wheel 299.9 MiB，FlashAttention 占一半）、pip 装进来的（FlashInfer 拆成源码包和两个超过 1 GB 的预编译包）、运行时 JIT 写进磁盘的。
- FlashInfer 先找预编译的 `aot_path`，没有才拿文件锁现编到 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`（H100 是 `90a`）；`flashinfer-jit-cache` 故意漏掉一些组合（head_dim 512）。
- 一个 `.so` 要对上三层 ABI：Python（`cp38-abi3`，DeepGEMM 的 pybind11 绑定例外，要按 Python 版本各编一份）、libtorch（`_C_stable_libtorch` 兼容 PyTorch ≥ 2.11）、CUDA 工具包与 GPU 架构。
- 架构列表决定体积：CI 卡 500 MiB，CUDA 12.9 的版本为此少编两个架构。
- 升 FlashInfer 0.6.16.post3 → 0.6.18 改四处：`requirements/cuda.txt` 两行、`docker/Dockerfile` 的 `FLASHINFER_VERSION`、重新生成 `docker/versions.json`；wheel 不重编，只重建镜像；三个包版本必须逐字一致，否则 `import flashinfer` 时抛 `RuntimeError`。

**常见误解**：「`pip install vllm` 就带了 FlashInfer 的全部 kernel」——只带源码包，`flashinfer-cubin` 不在 PyPI 上，没有 `nvcc` 时 `has_flashinfer()` 为假。另一个：「JIT 与 AOT 二选一」——预编译包是 JIT 的缓存预热。

原文：[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

### 13. 算子的准入与生命周期

**核心问题**：一个新模型带来一个新算子，它要过哪些关口才进入稳定集合，什么时候删？从 Day-0 跑通到进入稳定集合，要依次满足哪些条件？

**结论**：以 vLLM v0.28.0 的 IR 算子为准，依次是：Day-0，在模型代码里用 PyTorch 原语写出这个计算并跑通，它是语义定义和回退；契约，注册成带 schema 的算子，Fake 实现默认由参考实现充当，必须注册输入生成器，在 `IrOpPriorityConfig` 加字段；实验，手写 kernel 注册成 provider，`import` 时过 schema 逐字比对，测试里过注册矩阵、与 `native` 的容忍度比对和 `opcheck`，只有显式写 `--ir-op-priority` 才会用上；默认，在目标硬件上用 `benchmarks/kernels/ir/` 下的基准证明更快（手动运行、评审者判断），由 `.github/CODEOWNERS` 指派的维护者批准后写进平台的 `get_default_ir_op_priority`，这才算进入稳定集合。删：默认路径不用它、任何配置都不再把它换进来、测试和基准有替代去处之后，沿准入链倒着拆；kernel 不在弃用政策覆盖范围内，可以一次删掉，用户可见的开关要走三段流水线。

**必记**：

- 五个状态：提议 → 实验 → 默认 → 弃用 → 删除；实验这一关几乎全自动，进默认靠基准和人，弃用和删除靠政策和判断。
- 稳定集合两种：PyTorch 是带 `core` 标签的 193 个条目（去掉重载 164 个算子），一份不许破坏的接口承诺；vLLM 是平台默认优先级表和各优化级别默认打开的 pass，改一行就换。
- 四道自动检查：schema 逐字比对、`test_rms_norm_registration` 的注册矩阵、`test_impls` 的容忍度比对、`test_torch_opcheck`；只在 `vllm/ir` 或 `vllm/kernels` 改动时触发。
- 贯穿例子 `fused_add_rms_norm_static_fp8_quant`：2024-11 随 PR #9138 进入，默认配置下被 Inductor 的融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删。
- CUDA PagedAttention：最后一个包内调用者 2025-11-28 消失，2026-07-02 删除（随 v0.25.0 发布），中间七个月靠 `CMakeLists.txt`、测试和基准「活着」。
- PyTorch 删 ATen 算子要在兼容性检查的 allowlist 里加带日期的豁免，非 core 要用第四个元素声明，core 算子不能豁免。

**常见误解**：「没人调用的 kernel 会自然消失」——测试和基准也是调用者，会让它一直被编译和测试。另一个：「弃用政策保护所有东西」——vLLM 的政策只管用户可见的开关，不管 kernel。

原文：[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)。

### 14. 算子在库之间的流动

**核心问题**：一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？vLLM 为什么对 FlashAttention 维护自己的分支，对 DeepGEMM 却直接钉上游？

**结论**：下沉的条件是复用面大、接口能不带引擎私有状态、引擎不再频繁改它、库团队能承担回归；下沉分三步（库里有了、引擎切过去并保留回退、引擎删掉自己的），到第三步维护负担才真正转移。引擎拿回外部实现，是因为要上游没有的改动、要钉未发版的提交、要按自己的节奏改和回滚、要统一交付方式；程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎。FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（`cp_world_size`、`s_aux`、`fa_version`）、自己的 CMake 构建与包名、stable ABI 绑定；v0.28.0 之前一年改了 32 次钉的提交、3 次回滚，代价是与上游同步（分支独有 88 个非合并提交）。DeepGEMM 的 kernel vLLM 不改，钉上游 `nv_dev` 的一个提交即可，代价是按 Python 版本构建、留在 ABI 白名单、维护兼容层。SGLang 对 DeepGEMM 做了相反的选择，维护换成 TVM FFI 绑定的分支。

**必记**：

- 融合 all-reduce + RMSNorm：TensorRT-LLM 的内部 kernel → 2025-06-18 移植进 FlashInfer → SGLang 07-02、vLLM 07-11 接入 → vLLM 2026-02-11 在 `-O2` 下默认打开，前后 215 天。
- PagedAttention 走完三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；custom all-reduce 被复制进 SGLang 与 FlashInfer，没有引擎切过去，是复制不是下沉。
- 跨引擎复用：kernel 一份、接入代码两份（vLLM 在编译 pass 里替换，SGLang 在模型层调用），版本不同、各自升级、各自回滚。
- 沉到框架：torchtitan 改用 `nn.RMSNorm`（据 torchtitan 的提交说明，Llama 8B 吞吐 5233 → 5173，约 1.1%），PyTorch v2.9.0 的 `_fused_rms_norm` 让它不改代码就拿到融合 kernel。
- 止血：2026-02-15 发现 DeepSeek V3 NVFP4 上出错，vLLM 对未显式设置的用户关掉默认，02-20 升 FlashInfer 0.6.3 → 0.6.4 后重新打开；前提是引擎留着不融合的路径。

**常见误解**：「库里有了就算下沉了」——引擎没删自己的那份，维护负担没有转移。另一个：「钉上游没有代价」——DeepGEMM 的绑定逼 vLLM 按 Python 版本各编一份。

原文：[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。

### 15. 多硬件生态的形态与兼容

**核心问题**：新硬件的适配工作应该落在哪一层，面对算子分布形态不同的几种生态，框架怎样同时兼容？接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？

**结论**：插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退、`torch.distributed` 进程组后端）；vLLM 的平台类（`PlatformEnum.OOT`、设备类型、分发键、worker、通信类，经 `vllm.platform_plugins` 发现）；算子实现与默认选择（`import_ir_kernels` 注册的 provider、`get_default_ir_op_priority`、`get_attn_backend_cls`、`register_oot`、`register_linear_kernel`）；覆盖矩阵里的缺口与回退定义。不该碰的：算子契约与参考实现（`vllm/ir/ops/`、容忍度表）、模型代码、调度器与 KV cache 管理、其他平台的优先级表；需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。几种生态的差别在厂商覆盖到哪一层、代码放在哪：CUDA 上领域库由第三方填满；ROCm 的基础库与 CUDA 一一对应，领域库层由厂商的 AITER 提供；XPU 的引擎 kernel 在外部包；TPU 连平台类都在外部包。框架同时兼容它们，靠一份硬件无关的契约与参考实现、一份对任何来源开放的实现登记簿、由平台对象给出的默认选择。

**必记**：

- `PrivateUse1` 先实现 12 个分配、视图与拷贝算子，其余先拆组合实现、再退回 CPU；视图算子不能回退。
- 插件优先于内置平台，同时只能激活一个插件；`_enum` 是 `OOT`，框架判断不出是哪块卡。
- IR 算子与 `CustomOp` 不覆盖时走参考实现；attention 与低比特线性层不覆盖时报错（attention 没有参考实现）。
- ROCm 在开 CUDA Graph、`VLLM_ROCM_USE_AITER` 与 `VLLM_ROCM_USE_AITER_RMSNORM` 为真且不是 RDNA4 时，`rms_norm` 默认表是 `aiter, native`；`--enforce-eager` 时是 `vllm_c, native`。
- 四条回退（代价按字节数估算）：参考实现、模拟实现、组合实现是倍数级代价（NVFP4 模拟约 8 倍），`cpu_fallback` 是数量级代价（8192 token 时一次 RMSNorm 光拷贝约 17 ms、每步约 1.1 s）。
- 兼容的成本是乘出来的：低比特 9 种格式 × 4 个平台、95 个条目、71 个类；主流水线 211 个步骤，AMD 另有 192 个，插件平台只有一个 soft fail 的步骤。

**常见误解**：「新卡要跑 vLLM 得改模型代码」——改的是插件里的四类扩展点，模型代码不动。另一个：「缺算子就退 CPU，能跑就行」——每层都调的算子退 CPU，一步慢到秒级。

原文：[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)。

## 三、贯穿全系列的几条线

总纲列了三条线索：锚点线、RMSNorm 线、判据线。下面把每条落成一张表，再给一张概念表。

### 1. 锚点线：两张来源表，每篇加一层

一步训练与一步推理的两张来源表（总纲的锚点）在全系列里被反复拿出来，每篇在同一格上加一层：先看契约，再看属于哪一层库、为什么在那里，再看换实现时什么会失效，最后看换一家硬件时由谁提供。

| 锚点表的一格 | 契约（第一、二部分） | 归属与理由（第三部分） | 换实现时什么会失效（第三部分） | 换一家硬件（第四部分） |
|---|---|---|---|---|
| decode 的投影 GEMM | `F.linear`，M = 64 时 62.7 FLOP/B，带宽受限 | 厂商库 cuBLAS：行业标准原语 | 批不变模式下非量化线性层改走 Triton persistent matmul<br/>低比特时选中 kernel 就重排权重，只能加载时选一次 | ROCm：skinny GEMM、少数形状的 AITER Triton GEMM、其余 hipBLASLt<br/>新卡：`F.linear` 落到 `aten::addmm` 的 `PrivateUse1` 实现，没有就退 CPU |
| attention | 写进调用者预分配的 `output`<br/>按 `block_table` 读分页 KV | 领域库（vLLM 组织维护的 FlashAttention 分支）：读状态的接口能用显式参数表达 | 后端决定 KV cache 形状，构造时选一次<br/>显式指定不可用直接报错<br/>批不变要后端声明支持、KV 不切分 | 没有参考实现：插件不覆盖 `get_attn_backend_cls` 就报错 |
| KV 写入 | `reshape_and_cache_flash` 原地写 `Tensor! key_cache`，`slot_mapping` 用 -1 跳过补齐行 | 引擎专属：八个参数六个来自 vLLM 私有结构 | 新 KV 格式随 vLLM 两周一版（存储类型 5 → 17 种） | 新卡：由插件的 attention 后端的 impl 写，插件自己的 kernel |
| all-reduce + 加残差 + RMSNorm（TP=2） | IR 算子 `rms_norm` 的契约不变，只有融合 pass 启用且编译区间上界不超过融合上限，才替换匹配点 | 领域库 FlashInfer：进程组在创建工作区时传一次，耦合被拆开 | 从接入到默认 215 天<br/>DeepSeek V3 NVFP4 出错时引擎关掉默认，靠保留的不融合路径止血 | ROCm 上 `rms_norm` 默认表把 `aiter` 排前 |
| 采样 | 「对」按分布定义，FlashInfer 只保证统计上等价 | kernel 在领域库，请求状态与回退在引擎 | 有显式 seed 的请求让整批改用 vLLM 的实现 | `TopKTopPSampler` 按平台选；新卡走 `forward_native`（`aten::topk`、`softmax`） |
| MoE | 整层大算子，经不透明的 `moe_forward` 调用 | 框架在引擎，专家 GEMM 在领域库 | 调优文件缺失只打警告<br/>kernel 改了旧配置照样加载 | ROCm 上由 AITER 提供<br/>插件平台的未量化 MoE 一律返回 `UnquantizedMoeBackend.OOT`，交给插件 |
| 训练的 SwiGLU | `SwiGLUFunction` 返回新张量，保存 448 MiB（FP8 保存 224 MiB） | 引擎专属（Megatron-LM 的 `fusions`），代码由 `torch.compile` 生成也不改变归属 | FP8 保存带量化误差进梯度 | — |
| 训练的优化器 | 融合优化器一次更新多个参数张量 | TE、Apex（领域库）→ PyTorch（框架层）三级回退 | 退到最后一级变成 foreach，80 B / 参数，precision-aware 选项报错 | — |

Table: 锚点表的八格在各部分加上的层

**说明**：

1. **同一格的归属会随配置换层**：all-reduce + RMSNorm 那一格，TP=1 时由 Inductor 生成、`--enforce-eager` 时是 vLLM 自己的 kernel。所以[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)说归属要按调用点和配置说。
2. **「换实现时什么会失效」多半落在活得比进程长的东西上**：编译缓存、调优文件、钉的版本、JIT 缓存。总纲的寿命表把它们列在一起：治理管的就是这几行。
3. **训练侧两格的最后一列是「—」**：[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)以推理为例，只逐平台比较了 Llama 一层推理用到的算子。

### 2. RMSNorm 线：一个算子贯穿十五篇

| 篇 | 这一篇看 RMSNorm 的哪一面 | 必记 |
|---|---|---|
| [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html) | 契约与四个 provider，选择怎样不落空 | `native`、`vllm_c`、`oink`、`aiter`<br/>签名不一致在注册时 `ValueError` |
| [《算子的实现路线》](/operator-implementation-routes.html) | 开编译时为什么默认走参考实现 | 8 个 kernel / 36 B 对 1 个 / 4 B（主体张量单次读写模型）<br/>融合后 7 B，不透明 11 B |
| [《推理侧算子》](/inference-side-operators.html) | 一步推理里它由谁执行 | 开编译由 Inductor 生成，不开编译是 `_C.rms_norm` / `_C.fused_add_rms_norm` |
| [《训练侧算子》](/training-side-operators.html) | 训练要为反向留什么 | `_fused_rms_norm` 多返回 32 KiB 的 `rstd` |
| [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) | 训推为什么逐位不同 | PyTorch 的 kernel 舍入一次，vLLM 的参考实现舍入两次 |
| [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) | 同一个 RMSNorm 落在三层 | TP=2：pass 启用且编译区间上界不超过融合上限时，匹配点走 FlashInfer；未融合由 Inductor 生成，eager 走 vLLM |
| [《算子的放置判据》](/operator-placement-criteria.html) | 应该放在哪一层 | 交给框架与编译器 |
| [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) | 容忍度与批不变 | float16 放宽到 atol 1e-2<br/>线程上限随 token 数在 1024、256 之间换（hidden 4096、bf16 时实际 512 或 256 个线程） |
| [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) | 一个融合变体的一生 | `fused_add_rms_norm_static_fp8_quant` 被 Inductor 取代但还不能删<br/>注册矩阵写死在测试里 |
| [《算子在库之间的流动》](/operators-flowing-between-libraries.html) | 下沉到领域库、下沉到框架 | 融合 all-reduce + RMSNorm 215 天<br/>torchtitan 换 `nn.RMSNorm` 约 1.1% |
| [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) | 非 CUDA 平台怎样排进优先级 | ROCm `aiter, native`；同一份 `layernorm_kernels.cu` 经 hipify 编给 ROCm，规约不能把 warp 宽度写死成 32（GFX9 是 64）<br/>新卡只剩 `native` |

Table: RMSNorm 在各篇里看到的那一面

**说明**：同一个 RMSNorm 在十五篇里没有换过契约，换的是实现、选择、层和版本。**契约只写一份**这一条，是它能在 Inductor、FlashInfer、vLLM 的 kernel、AITER、新卡之间换来换去而结果可比的前提。

### 3. 判据线：每个决定在四部分各走一步

| 决定 | 第一部分：提出问题 | 第二部分：具体算子 | 第三部分：判据 | 第四部分：在生态上是否成立 |
|---|---|---|---|---|
| 拆多细 | 不透明算子挡住融合（[《算子的实现路线》](/operator-implementation-routes.html)） | `silu_and_mul` 与 `SwiGLUFunction` 两种粒度 | 原语与复合算子为主，整层只在 MoE（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)） | 选择层没分出来，新卡就得改模型代码；torchtitan 沉到 `nn.RMSNorm` 时契约不变 |
| 放哪层 | provider 可以来自引擎之外（[《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)） | 推理五处来源，训练两种分层 | 四层 + 六条判据，状态耦合优先（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)、[《算子的放置判据》](/operator-placement-criteria.html)） | 下沉三步、拿回四种程度；ROCm 的领域库层由厂商提供 |
| 谁先谁后 | 优先级表 `["vllm_c", "native"]` 与 `["native"]` | attention 后端按 GPU 选，优化器三级回退 | 好的选择层四个条件；四种选择策略（[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)） | 默认顺序由平台对象给出，部署者可覆盖 |
| 承诺到哪一级一致性 | 容忍度表 | RMSNorm 舍入一次对两次；确定性与批不变是两种问题 | 一致性四级（[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)）；承诺签在契约层；正确性由 CI 签字、性能靠人 | 跨引擎各钉各的版本、各自回滚；主仓库对插件的承诺只到接口 |

Table: 四个决定在四部分各走的一步

**说明**：总纲说每个问题的答案都是「看情况」，这张表就是「看什么情况」：每一行的第三部分那一格是可以逐条检查的判据，第四部分那一格说明它在多个库、多家硬件的尺度上仍然成立，只是代价变成了版本错配与按平台乘出来的测试。

### 4. 概念表

| 概念 | 一句话 | 详见 |
|---|---|---|
| 契约 | 名字、schema、可执行的参考语义、按数据类型的容忍度；只写一份，框架持有 | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)、[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)、[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| provider / 优先级表 | 同一契约的一个实现 / 平台默认、部署者可覆盖的有序候选，表尾必有 `native` | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)、[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)、[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |
| `supported` / `supports_args` | 平台能力，注册时算一次 / 参数能力，每次选择时求值 | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)、[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 不透明算子 | Inductor 看不进去的外部调用，融合在这里断开 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html) |
| 融合 pass | 补 Inductor 做不到的三类融合：手写算子、通信、引擎私有状态 | [《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)、[《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 算术强度 | $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 小时接近 M；H100 拐点 295 | [《推理侧算子》](/inference-side-operators.html)、[《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 推理五类契约 | 预分配输出、跨步状态、低比特格式、采样、可被 CUDA Graph 捕获 | [《推理侧算子》](/inference-side-operators.html) |
| 训练状态 | 保存给反向的张量、RNG 状态、优化器的矩、FP8 scale 与 amax 历史 | [《训练侧算子》](/training-side-operators.html) |
| 契约统一、实现分离 | 契约、参考实现、测试共用；kernel 按负载分组 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 四层 | 厂商库、领域库、框架与编译器、引擎专属；按作用范围分，与工具链正交 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| 六条判据 | 状态耦合、跨框架复用、算法收敛、硬件亲和、发版节奏、维护归属；状态耦合优先 | [《算子的放置判据》](/operator-placement-criteria.html) |
| 选择层四条件 | 有序候选、能力声明、必定成功的兜底、可解释可观测 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 批不变 | 同一请求在不同 batch 里逐位相同；强于确定性 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html)、[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 一致性四级 | 跨实现逐位相同、同实现批不变、容忍度内、分布一致 | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 调优配置 | kernel 的一部分，分开存放、键里没有 kernel 版本 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| 三种接入方式 | 按 commit 构建、pip 钉版本、运行时接入 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html)、[《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 三层 ABI | Python（`abi3`）、libtorch（stable ABI）、CUDA 与 GPU 架构 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) |
| 五个状态 | 提议、实验、默认、弃用、删除 | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) |
| 下沉三步 / 拿回四种程度 | 库里有、引擎切过去、引擎删掉 / 钉上游、维护分支、打补丁、移植 | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 插件四类扩展 | 设备扩展、平台类、算子实现与默认选择、覆盖矩阵与回退 | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |

Table: 系列概念与对应文章

## 四、常见误区

| 误区 | 事实 | 详见 |
|---|---|---|
| 一个算子就是一个 kernel | 算子有契约；一次调用可以展开成多个 kernel，多次调用也可以融合成一个 kernel | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html)、[《推理侧算子》](/inference-side-operators.html) |
| provider 的签名多一个参数，调用时才会出错 | `import` 时 schema 逐字比对就抛 `ValueError` | [《一个算子从需求到交付》](/operator-from-requirement-to-delivery.html) |
| 手写 kernel 总比编译器生成的快 | 开编译时它挡住融合，主体张量单次读写模型下，整段 11 B 对 7 B / 元素 | [《算子的实现路线》](/operator-implementation-routes.html) |
| prefill 和 decode 用的是两套算子 | 同一批 kernel，差在形状；不同的只有 CUDA Graph | [《推理侧算子》](/inference-side-operators.html) |
| decode 加大 batch 会更慢 | 带宽受限时读权重的下限不变，batch 64 → 128 吞吐接近翻倍 | [《推理侧算子》](/inference-side-operators.html) |
| FP8 保存激活没有代价 | 没有 scale，饱和与下溢的误差进梯度，反向临时多 448 MiB | [《训练侧算子》](/training-side-operators.html) |
| 训练和推理的算子应该完全分开 | 契约统一、实现分离：契约分两套就没有基准可比 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 用 Triton 写的算子就属于编译器层 | 层由谁维护定义决定，生成方式只是工具链 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| kernel 团队的性能承诺写在 kernel 的实现里 | 写在算子契约层：固定硬件、形状集合、阈值、自动执行 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| 硬件亲和度高就该放进厂商库 | 状态耦合优先：custom all-reduce 留在引擎 | [《算子的放置判据》](/operator-placement-criteria.html) |
| 选择失败总会退到一个能用的实现 | CUDA 的低比特表没有兜底，直接报错并列出全部理由 | [《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html) |
| 同一请求成批跑输出变了，是 bug | 默认只承诺容忍度级；开了批不变仍不同才是 bug | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 两边都开批不变，训推就一致 | 两边的 kernel 不同，规约顺序本来就不同 | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 新 GPU 没有 MoE 调优文件会报错 | 只打一条警告，用默认配置，结果正确、可能更慢 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| CI 能拦住性能退化 | 基准都要手动运行，比较脚本不以失败退出 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| vLLM 与 SGLang 可以装在同一个环境里 | 两边对 FlashInfer 各写一个 `==`，pip 无解 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) |
| 没人调用的 kernel 可以放着不管 | 测试、基准、`CMakeLists.txt` 让它一直被编译和测试 | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) |
| 库里有了，算子就下沉了 | 要引擎删掉自己的那份，维护负担才转移 | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 新卡缺算子就退 CPU，能跑就行 | 每层都调的算子退 CPU，一步慢到秒级 | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |

Table: 常见误区与事实

## 五、通关自测

### A. 判断与计算（10 题）

1. 判断：H100、vLLM v0.28.0 默认配置（开编译）、单卡，Llama 的 RMSNorm 跑的是 vLLM 手写的 CUDA kernel。

   <details markdown="1"><summary>答案</summary>

   错。开编译时 `CustomOp` 关闭、`rms_norm` 的默认优先级表是 `["native"]`，`VllmIRLoweringPass` 把参考实现的原语换进图，由 Inductor 和前后的加残差融合生成 Triton kernel。不开编译时才是 `["vllm_c", "native"]`、跑手写 kernel。

   </details>

2. 计算：H100 上 decode batch 为 64，`down_proj`（K = 14336，N = 4096，bf16）的算术强度是多少？8192 个 token 的 prefill 呢？各在拐点哪一侧？

   <details markdown="1"><summary>答案</summary>

   decode：$$1 / (\frac{1}{64} + \frac{1}{14336} + \frac{1}{4096}) = 62.7$$ FLOP/B；prefill：$$1 / (\frac{1}{8192} + \frac{1}{14336} + \frac{1}{4096}) = 2294$$ FLOP/B。拐点约 295：decode 在下面（带宽受限），prefill 在上面（算力受限）。

   </details>

3. 计算：Llama 3 8B、seq 8192、bf16、Megatron-LM，SwiGLU 一层为反向保存多少？打开 `fp8_input_store` 后 32 层一共省多少？torchtitan 的逐元素写法不开重计算呢？

   <details markdown="1"><summary>答案</summary>

   `SwiGLUFunction` 存 [8192, 28672] bf16：8192 × 28672 × 2 字节 = 448 MiB；FP8 保存 224 MiB 一层，32 层从 14 GiB 降到 7 GiB，省 7 GiB。逐元素写法存三个 [8192, 14336] bf16，672 MiB 一层、32 层 21 GiB。

   </details>

4. 计算：H100 上 8192 × 4096 的 bf16「加残差 + RMSNorm + 静态 FP8 量化」，不开编译与开编译默认配置按主体张量单次读写模型各搬多少数据？按 3.35 TB/s 估算各多久？

   <details markdown="1"><summary>答案</summary>

   33,554,432 个元素。按主体张量单次读写模型，且只用峰值带宽估算：不开编译两个 kernel、11 B / 元素，352 MiB，约 110 µs；开编译一个 Inductor kernel、7 B / 元素，224 MiB，约 70 µs。

   </details>

5. 计算：一个请求的 `block_table` 行是 [11, 6, 20]，block_size 16，本步写位置 37。`slot_mapping` 里是多少？

   <details markdown="1"><summary>答案</summary>

   37 // 16 = 2，取块号 20；37 % 16 = 5；slot = 20 × 16 + 5 = 325，写到块 20 的第 5 格。

   </details>

6. 判断：两卡张量并行、`--enforce-eager`，一个正好 1024 个 token 的 batch 的 all-reduce 走 custom all-reduce。

   <details markdown="1"><summary>答案</summary>

   错。消息 1024 × 4096 × 2 B = 8 MiB，`should_custom_ar` 要求严格小于 8 MiB，不走；对称内存可用时（H100 两卡上限 64 MiB）走对称内存，否则 NCCL。

   </details>

7. 判断：Llama-3-8B GPTQ 4 bit（group size 128、`desc_act: false`）从 H100 换到 compute capability 10.0 的 Blackwell，选中的线性层 kernel 不变。

   <details markdown="1"><summary>答案</summary>

   错。H100 上 `CutlassW4A8LinearKernel` 因激活不是 FP8 被拒，选中 `MacheteLinearKernel`；Blackwell 上 Cutlass W4A8 与 Machete 都要求算力正好是 90，AllSpark 只支持 80~89，选中 `MarlinLinearKernel`（最低算力 75）。

   </details>

8. 判断：vLLM v0.28.0 默认配置下，一个请求单独跑和混在 64 个请求里跑，贪心解码的输出不同，说明有 bug。

   <details markdown="1"><summary>答案</summary>

   错。默认只承诺容忍度级：`rms_norm` 按 token 数把线程上限定为 1024 或 256（hidden 4096、bf16 时实际是 512 或 256 个线程），Triton attention 在请求少、全是 decode 时把 KV 切 16 段，cuBLAS 按形状选 split-K；规约顺序不同、末位不同，logit 接近时 argmax 翻转。vLLM 的测试要求默认模式下出现这种差异。开了 `VLLM_BATCH_INVARIANT=1` 仍不同才是 bug。

   </details>

9. 计算：Mixtral-8x7B 用 TP=4 跑在 H100 SXM 上、bf16。vLLM 找哪个调优文件？一次调用 40 个 token 时用哪个键？

   <details markdown="1"><summary>答案</summary>

   `E=8,N=3584,device_name=NVIDIA_H100_80GB_HBM3.json`：中间维度 14336 / 4 = 3584，bf16 不写 `dtype`。M = 40 离 32 和 48 都是 8，取先遇到的 32。

   </details>

10. 计算：vLLM v0.28.0 默认装上的 NCCL 2.29.7 在 vLLM 发版时已经发布多少天？分别卡在哪两次钉版本上？

    <details markdown="1"><summary>答案</summary>

    178 天：NCCL 2.29.7（2026-02-27）→ PyTorch 2.13.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.29.7` 钉住（07-03，隔 126 天）→ vLLM v0.28.0 用 `torch==2.13.0` 钉住（08-24，再隔 52 天）。

    </details>

### B. 跨篇综合（3 题）

1. vLLM v0.28.0、两块 H100、Llama 3 8B，`post_attention_layernorm` 这次 RMSNorm 在 TP=2 默认、TP=1 默认、TP=2 `--enforce-eager` 三种配置下各由哪一层的什么执行？部署者把 `rms_norm` 的优先级改成 `vllm_c` 并开编译、模型是按张量静态量化的 FP8，又会怎样？

   <details markdown="1"><summary>答案</summary>

   [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)：TP=2 编译时，若 `AllReduceFusionPass` 启用且编译区间上界不超过融合上限，匹配的 all-reduce、加残差和 RMSNorm 一起换成 FlashInfer 的 `allreduce_fusion`（领域库）；否则 RMSNorm 由 Inductor 生成；TP=1 没有 all-reduce，RMSNorm 由 Inductor 生成（框架与编译器）；`--enforce-eager` 不编译，`vllm_c` provider 调 `_C.fused_add_rms_norm`（引擎专属）。[《算子的实现路线》](/operator-implementation-routes.html)与[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)：优先级表首项不是 `native`，`enable_norm_fusion` 为真，`RMSNormQuantFusionPass` 运行，「`fused_add_rms_norm` 后接静态 FP8 量化」被换成 `fused_add_rms_norm_static_fp8_quant`；这正是它还不能删的那类配置。若模型的 `rms_norm_eps` 不是模式里注册的 1e-5、1e-6，匹配不上，退成两个 kernel、11 B / 元素，比默认还差。

   </details>

2. 同一套部署从 H100 换到 compute capability 10.0 的 Blackwell：attention 后端、W4A16 线性层、`rms_norm` 的 `oink` provider、MoE 调优文件、wheel 里的机器码，各会怎样？

   <details markdown="1"><summary>答案</summary>

   attention：Blackwell 上候选表优先 `FLASHINFER`，Hopper 优先 `FLASH_ATTN`（[《推理侧算子》](/inference-side-operators.html)）。W4A16：Machete 要求算力正好 90，选中 Marlin（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)）。`oink`：要求 compute capability ≥ 10.0，`supported` 为真，但只有设了 `VLLM_USE_OINK_OPS=1` 才进表，默认表不变（[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)）。MoE：没有这块卡的文件就打一条警告、用 `get_default_config`，要在这块卡上跑 `benchmark_moe.py --tune`（[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)）。机器码：x86_64 发布列表含 10.0，通用 kernel 有机器码；只编了 `9.0a` 的 kernel（如 Machete）在这块卡上没有可用的机器码，真被调用就报 no kernel image（[《依赖、构建与交付》](/dependencies-build-and-delivery.html)）。

   </details>

3. RL 团队报告：rollout 用 vLLM、训练用 torchtitan，同一份 bf16 权重算出的 logprob 每 token 差约 1e-4 到 1e-3。按哪几篇的结论排查、判断要不要修？要做到逐位相同付出什么？

   <details markdown="1"><summary>答案</summary>

   [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)：先固定 batch 组成或两边都开批不变，排除随 batch 变的差异；确认精度格式相同（不是 FP8 对 bf16）；剩下是实现不同，各自和 fp32 参考比，都在容忍度内就是规约顺序的噪声，这个量级在 dense 模型上属于这一类，RL 可以用重算或截断的重要性采样处理。[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)：差异的来源是实现分离，例如同一个 RMSNorm，PyTorch 的 kernel 舍入一次、vLLM 的参考实现舍入两次；logprob 一边是 `-F.cross_entropy`、一边是 `_topk_log_softmax_kernel`。逐位相同要两边逐算子用同一个 kernel 且都批不变（TitanRL：统一模型定义、共用批不变 GEMM 与 softmax、`num_splits=1`、相同 NCCL 设置、并行度相同），代价是计算慢 2.4 到 2.9 倍。

   </details>

跨库迁移与设备回退在 [RMSNorm 通关任务](#rmsnorm-capstone) 中验收。

### C. 面试题（8 题）

1. 训练和推理的算子是不是分开的？有什么区别？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 契约统一、实现分离：schema、数学语义、PyTorch 原语写的参考实现、容忍度与测试共用一套；kernel 按负载分组，只有 cuBLAS 的 GEMM、NCCL 这类与负载无关的下层真正共用。(2) 分叉的根源两个：要不要反向（契约形式、保存什么、融合、验收），M 多大、变不变（`gate_up` 训练 2493、decode 62.9，拐点 295）。(3) 具体对照：同一个 SwiGLU，Megatron 返回新张量、存 448 MiB，vLLM 预分配输出、什么都不存；CUDA Graph 两边都用，训练录一张、形状不许变，推理按 51 个大小录多张；确定性在训练是跑两次相同，在推理是批不变。(4) 状态的时间尺度：训练以步和迭代为单位进 checkpoint，推理以请求为单位跨步、不进 checkpoint。(5) 代价：实现分离带来数值差，用容忍度与一致性模式管理。
   **追问方向**：契约也分两套行不行；RL 的训推 logprob 差怎么处理；prefill 和训练前向能不能共用 kernel。
   **好答案与一般答案的区别**：一般答案说「训练要反向、推理不要」；好答案给出算术强度的数字说明瓶颈相反，并说清共享边界在契约层、为什么契约不能分两套。

   </details>

2. 算子库分几层管理？各层由谁维护、怎样协作？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 四层按作用范围：硬件厂商库、独立领域库、框架与编译器、引擎专属；依赖只指向作用范围更大的层。(2) 工具链（CUTLASS、Triton、CuTe DSL）与分层正交，层由谁维护定义决定。(3) 发版节奏从 16 周到 2 周，下层版本到引擎是沿途钉版本延迟之和（NCCL 178 天）。(4) 层间契约四种：精确 wheel 版本、版本范围加运行时探测（120 处 `is_te_min_version`）、C ABI、算子 schema 与 Python API；契约越松越要测试补。(5) 归属按调用点和配置说：同一个 RMSNorm 落在三层。(6) 团队契约签在算子契约层：参考实现、容忍度、形状集合、硬件、基线与阈值，自动验收。
   **追问方向**：领域库怎样声明对 NCCL 的版本要求；`benchmark_rmsnorm.py` 为什么还不算承诺；新模型先用什么实现。
   **好答案与一般答案的区别**：一般答案按技术栈分层（CUDA / Triton / Python）；好答案按维护者与发版单位分，并能说出层间契约的形式和版本传递的延迟。

   </details>

3. 你的团队写了一个比现有实现快 30% 的融合 kernel，放进 vLLM、FlashInfer，还是硬件厂商的库？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先查状态耦合：把 schema 的每个参数追到产出它的地方，带引擎私有格式（KV 布局、`slot_mapping` 的 -1、进程组与 CUDA Graph 地址登记、每请求随机数）且拆不开的留在 vLLM。(2) 能拆先拆：读状态的 kernel 由库定义显式接口、引擎写翻译层；状态在初始化时传一次。(3) 无状态后依次看算法收敛（契约还在变先在引擎里迭代）、能否交给编译器（RMSNorm）、跨框架复用（多个引擎要 → FlashInfer 这类领域库）、行业标准原语（→ 厂商库）。(4) 发版与维护：领域库约 2 周一版、引擎钉版本；放下去要库团队能承担回归、引擎保留回退。(5) 代价不对称：放太高是复制，可以事后下沉；有状态的放太低很难收回。(6) 例子：KV 写入留引擎，FP8 块量化 GEMM 交 DeepGEMM，融合 all-reduce 交 FlashInfer。
   **追问方向**：custom all-reduce 硬件亲和度很高为什么留在引擎；采样 kernel 交出去后带 seed 的请求怎么办；下沉后出了回归谁止血。
   **好答案与一般答案的区别**：一般答案按「通用就往下放」；好答案先查参数来源，说出状态耦合优先的理由和能拆先拆的两种拆法，并给出放错层的不对称代价。

   </details>

4. 同一个算子有多个实现时，由谁、按什么来选？选不到怎么办？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) DispatchKey 按张量身份选，一键一实现；推理引擎在其上按策略再选一次。(2) vLLM 四套机制：`CustomOp`、低比特线性层的有序表、IR 优先级表、attention 后端；决定时间随耦合程度（牵动权重或 KV 布局的构造时选一次）。(3) 好的选择层四个条件：有序候选（平台默认、部署者覆盖）、能力声明、必定成功的兜底、可解释可观测。(4) 回退按粒度与时间点设计：逐次的静默留计数，启动时一次的有兜底就告警、没兜底就报错并列全部理由，显式指定的不可用要报错。(5) 兜底的代价：W4A16 反量化兜底 1.07 → 9.4 ms。(6) 越层写法（模型代码、launch 函数、环境变量）要收回到候选表与优先级配置。
   **追问方向**：为什么低比特线性层不能逐次选；整层大算子什么时候值得；怎样让线上「到底跑了哪个 kernel」可查。
   **好答案与一般答案的区别**：一般答案说「按性能排序选第一个」；好答案说出选择时间点由状态耦合决定、四个条件，以及静默回退与报错的分界。

   </details>

5. 推理结果和训练结果对不上，是 bug 还是可以接受的误差？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 根源是浮点加法不满足结合律，规约在 GEMM 的 K、RMSNorm 的平方和、attention 的 KV、all-reduce 里都有。(2) 三种来源依次排除：同实现随 batch 组成（开批不变看是否消失）、精度格式（FP8 的误差有方向，用分布级指标）、不同实现（各自和高精度参考比，超容忍度的一边有 bug，逐层导出找第一个出差的算子）。(3) dense 模型上规约顺序带来的 logprob 差 1e-4 到 1e-3，可由算法侧处理。(4) 一致性四级与代价：逐位相同慢 2.4 到 2.9 倍；框架默认只承诺容忍度级。(5) 谁签字：要哪一级由结果的使用者决定，每一级落成一个会失败的检查。(6) 批不变模式在 Hopper 与 Ampere 上的不同做法。
   **追问方向**：批不变和确定性的区别；FP8 量化模型怎样验收；Hopper 上为什么只关 split-K。
   **好答案与一般答案的区别**：一般答案说「浮点误差，正常」；好答案给出判别顺序、各级一致性的代价和签字方，并区分有方向的格式误差与无方向的顺序噪声。

   </details>

6. 外部 kernel 库引进来之后，版本和性能回归由谁负责？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三种接入方式决定责任：按 commit 构建时构建、体积、ABI 归引擎；pip 钉版本时跟上游节奏、一个环境一个版本；运行时接入时兼容性交给部署者。(2) 升级一个 pip 依赖要改钉版本、重建镜像、跑全量测试、核对性能；能力探测会把接口不兼容变成静默的性能回归。(3) 两个引擎钉不同版本，各自升级、各自回滚，JIT 缓存各编各的。(4) 回归体系：kernel 层与引擎层基准都要手动跑；调优配置里没有 kernel 版本，kernel 改了旧配置照样加载。(5) 下沉后的分工：库修 kernel 并发版，引擎负责发现、按条件关默认、改钉版本、再打开，前提是保留不融合 / 不替换的路径。(6) 拿回的四种程度：钉上游、维护分支、打补丁、移植。
   **追问方向**：vLLM 为什么维护 FlashAttention 分支却钉 DeepGEMM 上游；FlashInfer 升级要改哪几处；怎样让调优配置的过期可见。
   **好答案与一般答案的区别**：一般答案说「谁引入谁负责」；好答案按接入方式划责任，说出回归在哪里会静默发生，以及引擎保留回退路径的意义。

   </details>

7. 新硬件进来，适配工作落在哪一层？框架怎样同时兼容几种硬件生态？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 插件四类：设备扩展（`PrivateUse1`、12 个最小算子、CPU 回退、进程组后端）、平台类（`vllm.platform_plugins`）、算子实现与默认选择（provider、优先级、attention 后端、`register_oot`、`register_linear_kernel`）、覆盖矩阵与回退。(2) 不碰：契约与参考实现、模型代码、调度器与 KV cache、其他平台的优先级表。(3) 生态形态不同：CUDA 第三方填满领域库，ROCm 由 AITER 提供，XPU 引擎 kernel 在外部包，TPU 连平台类都在外部。(4) 兼容靠一份契约、开放的登记簿、平台给的默认选择，按能力查询不按名字判断。(5) 回退代价：参考 / 模拟 / 组合是倍数级，CPU 回退是数量级；attention 没有参考实现。(6) 成本是乘出来的：9 格式 × 4 平台 95 个条目，插件在主仓库只有一个 soft fail 步骤。
   **追问方向**：ROCm 怎样把 AITER 的 RMSNorm 排进优先级；两个插件同时激活会怎样；插件平台怎样拿到低比特 kernel。
   **好答案与一般答案的区别**：一般答案说「实现一个后端」；好答案按层列出插件的四类工作与禁区，并说明哪些缺口能静默回退、哪些必须报错。

   </details>

8. 一个算子该写成原语组合交给编译器，还是手写？团队应该押注哪些 kernel 技术栈？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 四条路线：原语组合、编译器生成、图上替换、手写，不互斥。(2) 「快不快」要放到整张图上算（字节数按主体张量单次读写计）：不开编译时手写快（8 个 kernel / 36 B 对 1 个 / 4 B），开编译时原语可融合（7 B）、不透明手写挡住融合（11 B）。(3) 不透明算子四项代价：融合断开、Fake 实现、函数化、选择固化进编译产物。(4) 单点快得多时用融合 pass 补回（块量化 FP8 的 `RMSNormQuantFusionPass`）。(5) 技术栈按场景押注：核心路径 CUTLASS / CuTe 系，大量融合交给编译器或 Triton，其他硬件用厂商语言，新语言先小范围试；每多一种就多一套构建、预热、测试、调优配置和人。(6) CUDA Graph 切口也是融合边界；JIT 技术栈要在捕获前预热。
   **追问方向**：vLLM 已有 Inductor 为什么还要融合 pass；超过 512 token 为什么不用图；Helion 在 v0.28.0 里的状态。
   **好答案与一般答案的区别**：一般答案说「热点手写、其余编译」；好答案用字节数说明不透明算子的代价，并把技术栈的数量当成要控制的成本。

   </details>

### D. 通关任务：把 RMSNorm 交给两个消费方 {#rmsnorm-capstone}

算子库提供一个新实现，两个推理引擎分别接入。初始状态都走旧实现；给新实现补齐验收后才改默认。用无权重 RMSNorm 代替真实的融合 all-reduce + RMSNorm：这里不做集合通信、不接真引擎、不实现反向。CPU 只验注册、选路、兼容与门禁机制；GPU 性能要在目标卡上另测。生态案例以推理为主，不用这次结果推断训练支持。

#### 契约、两个实现与故障注入 {#rmsnorm-contract}

输入是 CPU 上有限的 float32，推理前向，最后一维非空；此练习的数值样本取零、常规幅值和非连续布局。逐行计算 `x / sqrt(mean(x²) + 1e-5)`，返回同形状、同 dtype 的连续新张量，不修改输入。旧 provider 用显式公式和 float64 中间值，新 provider 用 ATen 的 RMSNorm；两个注册入口共用一个 Fake 定义。参考值不调用候选实现。验收容忍度是 `atol=2e-6, rtol=1e-5`，不是低精度或任意幅值的承诺。

用 Python 3.12，把代码保存为 `rmsnorm_capstone.py`。PyTorch 钉到 v2.14.0：

```bash title="运行 RMSNorm 的正向验收与缺陷注入"
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.14.0
python rmsnorm_capstone.py verify
python rmsnorm_capstone.py bad-numbers
python rmsnorm_capstone.py bench
python rmsnorm_capstone.py slow
```

交付测试记录，包括命令退出码。`verify` 必须通过：两份实现各跑 `opcheck`、与参考公式独立比对，两个适配器都验证输出和实际 provider。`bad-numbers` 给候选输出加 0.01，不改变 shape、dtype 或 stride：`opcheck` 仍通过，独立数值检查必须失败。只看 `opcheck` 绿灯不能准入。

```python title="rmsnorm_capstone.py：两个 CPU provider、两个适配器和准入门禁"
import argparse
import time
from statistics import median

import torch
import torch.nn.functional as F

EPS = 1e-5
INJECT_WRONG = False


def reference(x):
    z = x.double()
    return (z / (z.square().mean(dim=-1, keepdim=True) + EPS).sqrt()).float()


@torch.library.custom_op("lab::rms_reference", mutates_args=(), device_types="cpu")
def old(x: torch.Tensor) -> torch.Tensor:
    return reference(x).contiguous()


@torch.library.custom_op("lab::rms_library", mutates_args=(), device_types="cpu")
def new(x: torch.Tensor) -> torch.Tensor:
    y = F.rms_norm(x, (x.shape[-1],), eps=EPS).contiguous()
    return y + 0.01 if INJECT_WRONG else y


def fake(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


old.register_fake(fake)
new.register_fake(fake)


def eligible(x):
    return x.is_contiguous() and x.shape[-1] == 4096


def select(x, prefer_library):
    if x.device.type != "cpu" or x.dtype != torch.float32 or x.shape[-1] == 0:
        raise ValueError("expected CPU float32 with a nonempty hidden dimension")
    provider = new if prefer_library and eligible(x) else old
    return provider(x), "library" if provider is new else "old"


def engine_rows(x, prefer_library):
    if x.ndim != 2:
        raise ValueError("expected [tokens, hidden]")
    return select(x, prefer_library)


def engine_batched(x, prefer_library):
    if x.ndim != 3:
        raise ValueError("expected [batch, tokens, hidden]")
    y, provider = select(x.flatten(0, 1), prefer_library)
    return y.reshape(x.shape), provider


def check_result(y, x):
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert y.is_contiguous()
    torch.testing.assert_close(y, reference(x), atol=2e-6, rtol=1e-5)


def verify():
    dense = torch.randn(8, 4096)
    strided = torch.randn(4096, 8).T
    narrow = torch.randn(8, 1024)
    zeros = torch.zeros_like(dense)
    for op in (old, new):
        for x in (dense, strided):
            torch.library.opcheck(op, (x,))
    print("opcheck: PASS")
    for op in (old, new):
        for x in (dense, strided, narrow, zeros):
            check_result(op(x), x)

    for x, expected in ((dense, "library"), (strided, "old"),
                        (narrow, "old"), (zeros, "library")):
        for adapter, inp in ((engine_rows, x), (engine_batched, x.unsqueeze(0))):
            for prefer_library, provider in ((False, "old"), (True, expected),
                                              (False, "old")):
                y, actual = adapter(inp, prefer_library)
                assert actual == provider, (actual, provider)
                check_result(y, inp)
    for adapter, x in ((engine_rows, dense), (engine_batched, dense.unsqueeze(0))):
        try:
            adapter(x.double(), True)
        except ValueError:
            pass
        else:
            raise AssertionError("unsupported dtype was accepted")
    print("numerical contract, both adapters and rollback: PASS")


def compare(candidate, slow=False):
    x = torch.randn(64, 4096)
    repeats, limit = 40, 0.10

    def sample(op, inject):
        for _ in range(10):
            op(x)
        start = time.perf_counter()
        for _ in range(repeats):
            op(x)
        if inject:
            time.sleep(0.05)
        return (time.perf_counter() - start) / repeats

    breaches = []
    for trial in range(2):
        baseline, proposed = [], []
        for i in range(5):
            if (i + trial) % 2:
                b = sample(candidate, slow)
                a = sample(old, False)
            else:
                a = sample(old, False)
                b = sample(candidate, slow)
            baseline.append(a)
            proposed.append(b)
        a, b = median(baseline), median(proposed)
        delta = b / a - 1
        breaches.append(delta > limit)
        print(f"round {trial + 1}: old={a * 1e6:.1f} us, "
              f"candidate={b * 1e6:.1f} us, delta={delta:+.1%}, limit={limit:.0%}")
    if all(breaches):
        raise SystemExit("FAIL: regression reproduced")
    if any(breaches):
        raise SystemExit("HOLD: regression not reproduced")
    print("performance gate: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["verify", "bad-numbers", "bench", "slow"])
    mode = parser.parse_args().mode
    INJECT_WRONG = mode == "bad-numbers"
    torch.set_num_threads(1)
    torch.manual_seed(7)
    with torch.no_grad():
        if mode in ("verify", "bad-numbers"):
            verify()
        else:
            compare(new, slow=mode == "slow")
```

#### 热路径覆盖与性能门禁 {#rmsnorm-coverage}

以一个目标模型定分母。例如为 Llama 3 8B 推理列出 prefill 与 decode 的归一化调用族，将实测的形状、dtype、设备和布局写进表。每一格是「调用点族 × 工作负载 × 形状或区间 × dtype × 设备 × 布局」中的一个去重组合，先冻结清单再统计：原生、组合、回退、不支持四项之和必须等于总格数；不能删掉不支持的格子来提高覆盖。每格记预期与 trace 实际命中的实现、证据和负责人。

| 设备 / 工作负载 | 形状、dtype、布局 | 预期路径 | 负责人 |
|---|---|---|---|
| CPU / 模拟 decode | `[8, 4096]`、float32、连续 | 原生路径：命中库 provider，调用 ATen RMSNorm | 领域库 |
| CPU / 模拟 decode | `[8, 4096]`、float32、转置视图 | 回退：候选不支持这个布局，命中旧实现 | 引擎 |
| CPU / 旧版基线 | `[64, 4096]`、float32、连续 | 组合：默认由参考公式的原语完成 | 引擎 |
| 目标卡 / 真实 decode | `[64, 4096]`、bf16，连续 | 未接入前记不支持，不计 CPU 回退为支持 | 平台插件 |

表：覆盖登记示例，CPU 记录不计入目标卡的覆盖分子

性能记录要带硬件、软件版本、形状、线程数、基线版本和阈值。`bench` 固定 CPU 单线程与 `[64, 4096]`，预热后交替测旧实现与候选，以每轮五对样本的中位数比值判定：示例预算为 +10%，两轮都超出则失败，只有一轮超出则暂停准入。`slow` 在候选的计时窗口里注入等待，必须复现退化并以非零状态退出。这验证门禁会关，不是库在目标卡上的性能结论。上线前另在目标卡固定负载、独立重启交替复测，既测算子又测引擎吞吐与延迟，阈值由基线与服务预算事先确定。

#### 两个消费方共用一份契约 {#rmsnorm-consumers}

[《算子在库之间的流动》](/operators-flowing-between-libraries.html)的先例是 FlashInfer 维护融合实现，vLLM 通过 pass 换图，SGLang 从模型层调用。练习中的两个薄适配器分别接收 `[tokens, hidden]` 与 `[batch, tokens, hidden]`；后者只扁平化前两维、恢复输出形状，不复制公式或放宽容忍度。两个消费方都跑同一套数值、布局、能力拒绝和选路断言。

| 契约 / 库版本 | 消费方 | 必须验证 | 签字方 |
|---|---|---|---|
| v1 / 旧版 | 行适配、批适配 | 两端都能用旧实现，契约套件通过 | 两个引擎各自签字 |
| v1 / 新版 | 行适配、批适配 | 允许的输入命中新 provider；不匹配的输入命中旧实现 | 领域库签数值与版本；两引擎签集成 |
| 未声明兼容的版本或设备 | 各自的适配器 | 不切默认，留下拒绝原因；无受支持实现则明确报错 | 引擎签止血；平台插件签设备支持 |

表：两个消费方的支持矩阵样例

交付时把「旧版」「新版」换成可复现的包版本或提交，给两侧各列支持的 torch、库与设备组合。领域库发布契约、共享样例和版本兼容说明；各引擎独立钉版，维护参数转换、能力探测及本方集成回归；插件声明设备能力与其二进制兼容范围。库修内核，引擎止血，不用等两个消费者同一天升级。

#### 改默认、回滚与删除 {#rmsnorm-rollout}

1. **改默认**：库的共享套件和两个引擎的矩阵都过，目标卡的性能门禁通过，未覆盖格有负责人。引擎负责人批准后按受支持的组合打开默认，记录 provider 命中与回退原因。不能只记录开关值。
2. **回滚**：在 `verify` 中，两个消费方分别断言「旧默认 → 实验新默认 → 旧默认」三次实际命中；不合条件的输入始终走旧 provider，回滚后仍要通过同一数值检查。真实上线时由引擎值班人员关开关或退钉版，抓 trace 确认旧 provider 恢复；若选择被编进图，重新生成受影响的编译产物。
3. **删旧实现**：两端都迁移、支持期内的旧配置已迁走，目标覆盖缺口不再依赖旧 provider，替代回退已演练，且观测窗口内没有旧路径调用。两引擎维护者各自签字后才删各自的旧代码、开关和测试项；保留契约与参考测试。这个 CPU 样例仍靠旧 provider 覆盖非连续布局和较小隐藏维，**不能删**。

通关交付四件东西：可运行代码与正负用例结果、带分母的覆盖与性能记录、两个消费方共同验收的契约与支持矩阵、改默认与回滚记录及删除判据。缺一件就没有走完迁移。

### E. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出各篇各讲什么；知道 provider、优先级表、不透明算子、四层、六条判据、批不变、调优配置、下沉、`PrivateUse1` 这些名词 |
| 掌握 | A 组能不翻书答对 8 题以上<br/>B 组能解释每题的取舍<br/>RMSNorm 通关任务的四份产物都能由其他人复验 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释各篇里反直觉的结论（开编译时参考实现更快、硬件亲和度高的算子留在引擎、默认模式要求成批输出不同、kernel 改了旧配置照样加载、库里有了不算下沉）为什么成立<br/>能说出每个机制的代价：字节、毫秒、天数、人 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组 3 题、C 组每题能说出一半以上要点，且 RMSNorm 通关任务的四份产物全部通过验收。

## 六、下一步

本系列讨论的是 AI-Infra 引擎层在「算子」这个横截面上的组织与治理：一个算子由什么组成、放在哪一层、多个实现怎样共存、怎样保持正确、快、能交付，以及算子在库之间、在硬件生态之间怎样流动。以下方向与它紧邻，但不在范围内：

- **怎样写一个快的 kernel**：CUDA 执行模型、Roofline、访存与 Tensor Core、FlashAttention 的算法，在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。本系列只用算术强度判断瓶颈在哪一侧，不讲 kernel 内部怎样写。
- **算子系统本身的机制**：schema、DispatchKey、`torch.library`、C++ 扩展与 `torch.compile` 的三段，在[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。本系列把这些机制当作已知，只讲推理引擎在它们之上叠的选择层。
- **ML 编译器的内部**：Inductor 怎样调度与融合、Triton 编译器的 pass 与 layout。本系列把 Inductor 当作四层里的一层算子来源，只讨论它和手写 kernel 怎样分工。
- **推理引擎的其他部分**：调度、KV cache 管理、Platform 与 Attention Backend 的抽象，在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。本系列只看这些部分对算子提出的要求（`slot_mapping`、`block_table`、CUDA Graph 捕获）。
- **训练的并行策略与显存账**：TP / PP / FSDP、重计算的策略选择、checkpoint 格式，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。本系列只讲重计算与卸载对算子的要求。
- **集合通信的内部**：NCCL 的算法与通道、RDMA，在[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。本系列只讲 all-reduce 的几种实现怎样按消息大小选、怎样和 RMSNorm 融合。
- **量化算法本身**：GPTQ 的误差模型、FP8 与 FP4 格式的精度取舍，在[《高效推理与压缩（算法侧）：解码、投机、量化与 KV》](/efficient-inference-and-compression-for-llms.html)。本系列只讲低比特格式作为算子契约的一部分：权重布局属于 kernel、候选表怎样选。
- **训推不一致的算法侧处理**：重要性采样修正、off-policy 的容忍程度，在[《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》](/rl-post-training-infrastructure.html)。本系列只回答差落在哪些算子上、怎样判别与消除。
- 本系列在整张地图上的位置（L4 引擎层）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《算子工程：从一个 kernel 到算子库生态》](/operator-engineering-from-kernel-to-library-ecosystem.html)。

[^q0]: 十四个，即总纲「最终目标」表里的十四个问题：一个工业级算子由哪几部分组成（契约、实现、选择、与编译器的接口、测试、交付）；该组合、交给编译器还是手写、用什么技术栈（四条路线、不透明算子的代价、按场景押注）；推理一步每个算子来自哪个库（五处来源、五类契约）；训练一步每个算子来自哪个库（两种分层、反向与保存、重计算、优化器、FP8 状态）；训练和推理的算子是不是分开的（契约统一、实现分离）；算子库分几层、各层归谁（四层、发版节奏、层间契约、承诺签在契约层）；新算子放哪一层（六条判据、状态耦合优先）；多实现怎样选、怎样回退、拆多细（四套机制、四个条件、回退设计、整层算子）；结果对不上是不是 bug（三种不一致、四级一致性）；线上是不是最快、会不会悄悄变慢（调优配置的生命周期、四种选择策略、回归体系）；外部算子库怎样引入和升级（三种接入方式、JIT 与 AOT、三层 ABI）；新算子怎样进入稳定集合、什么时候删（五个状态、关口、倒着拆）；什么时候下沉、什么时候拿回（三步、四种程度）；新硬件怎样接入、几种生态怎样同时兼容（插件四类、一份契约加登记簿加平台默认）。详见[第二章](#二逐篇回顾)。
[^q1]: 算术强度 $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$、H100 拐点 295：decode batch 64 的 `down_proj` 62.7、`gate_up` 62.9，prefill 2294，训练 `gate_up` 2493；`rms_norm` 不开编译 8 个 kernel / 36 B 对 1 个 / 4 B（主体张量单次读写模型），开编译融合 7 B、不透明 11 B；SwiGLU 一层 672 / 448 / 224 MiB；`rstd` 32 KiB；fused AdamW 28 B 对 foreach 80 B；2585 个 schema、209 条 `backward`、688 条求导规则、`core` 193 个条目；发版节奏 16 / 8 / 4.5 / 2 周，NCCL 到 vLLM 178 天；低比特 CUDA 8 个候选，反量化兜底 1.07 → 9.4 ms；bf16 rtol 1.6e-2、`rms_norm` 的 float16 atol 1e-2，逐位相同慢 2.4 到 2.9 倍；330 个 MoE 调优文件、18 × 1920 次测量、61 个带 `triton_version`、9 个拼不出；8 个外部项目（5 + 3），vLLM 钉 FlashInfer 0.6.16.post3、SGLang 钉 0.6.18；融合 all-reduce + RMSNorm 215 天；`PrivateUse1` 12 个最小算子，低比特 95 个条目，CPU 回退每步约 1.1 s。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 判断、跨篇分析和面试题只能验收能否说清；[RMSNorm 通关任务](#rmsnorm-capstone)还要交付可复验的代码、覆盖与性能记录、共享契约与支持矩阵、迁移与回滚记录。两部分都过才算掌握。详见[通关自测](#五通关自测)。
