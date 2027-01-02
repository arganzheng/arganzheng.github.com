---
layout: post
series: operator-engineering
title: "算子工程（13）：系列总结与通关自测"
subtitle: "Operator Engineering: Series Recap and Final Self-Test"
tags: [Operator, Kernel, PyTorch, vLLM, SGLang, Megatron-LM, FlashInfer, AI, AI-Infra]
catalog: true
date: 2026-09-13 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-29**：本系列的源码引用基于 vLLM v0.35.0，训练侧是 torchtitan v0.5.0、Megatron-LM core_v0.21.0、TE v2.22.0；讲迁移、弃用、升级的例子保留事件当时的版本。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

本系列的正文回答了[总纲](/operator-engineering-from-kernel-to-library-ecosystem.html)提出的一个问题：**几百个算子作为一个整体怎么组织、怎么管**。四部分依次回答有哪些算子、放在哪、怎样管住、换硬件会怎样：第一部分把一步推理与一步训练的每个算子追到来源（[《推理侧算子》](/inference-side-operators.html)、[《训练侧算子》](/training-side-operators.html)、[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)）；第二部分讲每个算子现在在哪一层、应该在哪一层、怎样搬（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)、[《算子的放置判据》](/operator-placement-criteria.html)、[《算子在库之间的流动》](/operators-flowing-between-libraries.html)）；第三部分讲怎样保证一直正确、一直快、装得上，怎样进出（[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)到[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)四篇）；第四部分看多硬件生态（[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)），最后一篇[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)从这些现状提出设计主张。单个算子怎样实现、怎样接进引擎、多个实现怎样选、上线后怎样排障，由前置的[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)讲，这里不回顾。源码基线是 vLLM v0.35.0、PyTorch v2.14.0、torchtitan v0.5.0、Megatron-LM core_v0.21.0、TE v2.22.0、SGLang v1.0.1、FlashInfer 0.7.6.post1，硬件默认 H100 SXM。

各篇自测考核单篇的机制，这里把各篇连起来：先用题目练归属、排查和取舍，再用 [RMSNorm 通关任务](#rmsnorm-capstone) 验收从注册到迁移的全过程。

> **读完这个系列，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

## 一、总览：系列回答的问题与主线

《算子开发》把一个算子拆成一份契约、多个实现和一层选择。本系列在这之上的一句话主张是：**契约只写一份、由框架持有；实现按负载和硬件分开、按判据放进不同的库；正确、性能、交付各有一套持续的保证。**

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 结论 |
|---|---|---|---|
| [01 推理侧算子](/inference-side-operators.html) | 推理算子比前向 kernel 多出什么？ | prefill 与 decode 用同一组调用，差在形状<br/>五类契约：预分配输出、跨步状态、低比特格式、采样、可被 CUDA Graph 捕获；前四类训练不需要，CUDA Graph 两边都用 | decode batch 64 的 `down_proj` 62.7 FLOP/B，prefill 2294，拐点 295<br/>读一遍权重 15.0 GB、4.48 ms<br/>slot = 块号 × 块大小 + 块内偏移，默认块大小 64，补齐行 -1<br/>custom all-reduce 小于 8 MiB<br/>两卡张量并行一步 65 次 all-reduce（含嵌入层）<br/>组大小 128 的 4 bit 权重每个 4.125 bit，15.0 GB → 3.87 GB |
| [02 训练侧算子](/training-side-operators.html) | 训练算子多出什么？换一种做法又变什么？ | 多出来的都是状态：保存给反向的张量、随机数状态、优化器的矩<br/>PyTorch 原生的一步几乎全用 PyTorch 自带的算子；换成 Megatron-LM + TE，这几样一个不少，换的是实现和位置 | SwiGLU 一层逐算子 672 MiB（32 层 21 GiB），编译后 448 MiB；Megatron-LM 的写法 448 MiB，FP8 保存 224 MiB<br/>重计算四档一层存约 1088 / 736 / 288 / 64 MiB<br/>`rstd` 32 KiB<br/>fused AdamW 28 B / 参数，foreach 80 B<br/>TE 的 amax 历史 [1024, 3] 与 [1024, 2]<br/>模型状态 16 B / 参数，8B 模型每卡约 16.1 GB<br/>bf16 主权重里 0.0003 的更新被舍入掉 |
| [03 训练算子与推理算子的对比](/training-vs-inference-operators.html) | 训练和推理的算子是不是分开的？ | 契约统一、实现分离<br/>分叉的两个根源：要不要反向，M 多大、变不变<br/>推不出的：KV cache、采样、库来源 | `gate_up` 训练 2493、decode 62.9<br/>209 条 `backward` 定义、688 条求导规则<br/>vLLM 按 51 个 token 数录 CUDA Graph<br/>同一个 RMSNorm 训练一步存约 4.06 GiB 给反向，推理存 0<br/>prefill 的 M 和训练一样是 8192，签名和保存却和 decode 相同<br/>`gate_up` 由带宽受限转算力受限的交叉点 M ≈ 322 |
| [04 算子库的分层与归属](/operator-library-layering-and-ownership.html) | 分几层、归谁、契约签在哪？ | 四层按作用范围分：厂商库、领域库、框架与编译器、引擎专属<br/>工具链与分层正交，一个库以哪种 kernel 语言为主按所在的层定<br/>承诺签在算子契约这一层 | 发版间隔：NCCL 约 14 周、PyTorch 约 8 周、TE 约 4 周、引擎 2 周出头、FlashInfer 约 1.5 周<br/>NCCL 2.30.7 发布 149 天后才进 vLLM，到 v0.35.0 已 186 天<br/>Megatron-LM 142 处 `is_te_min_version`<br/>定层两问：接口由谁定义、给多大范围用；在哪个 wheel 只决定修复怎样到用户<br/>`==2.29.7` 与 `>=2.30.7` 无交集，pip 会换掉 torch |
| [05 算子的放置判据](/operator-placement-criteria.html) | 新算子放哪一层？ | 六条判据，状态耦合优先<br/>能拆先拆：读状态的 kernel 交出去，翻译层留下<br/>拿不准时先放高一层：太高可以事后下沉，太低很难收回 | `reshape_and_cache_flash` 八个参数六个来自 vLLM 私有结构<br/>KV 存储类型 5 → 23 种<br/>DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 编译<br/>修复最晚多久到用户：引擎 23 天、FlashInfer 38 天、PyTorch 127 天、NCCL 309 天<br/>补齐行约定 vLLM 用 -1、SGLang 用 0 号 slot |
| [06 算子在库之间的流动](/operators-flowing-between-libraries.html) | 什么时候下沉，什么时候拿回来？ | 下沉三步：库里有、引擎切过去、引擎删掉自己的<br/>拿回四种程度：钉上游、维护分支、打补丁、移植<br/>跨引擎复用时 kernel 一份、接入代码两份 | 融合 all-reduce + RMSNorm 从接入到默认 215 天<br/>FlashAttention 分支一年改 35 次钉的提交、106 个独有提交<br/>DeepGEMM 钉上游 160 天后改成分支<br/>torchtitan 换 `nn.RMSNorm` 损失约 1.1%<br/>FlashInfer 融合工作区每卡：`mnnvl` 后端约 384 MiB，`trtllm` 约 512 MiB（两卡、8192 token，推算）<br/>H100 两卡上限 8192 token，正好等于默认 `max_num_batched_tokens`<br/>迁移五步：判断何时迁、接口适配、双实现对拍、切换开关、删旧实现 |
| [07 数值契约与训推一致](/numerical-contracts-and-train-inference-consistency.html) | 对不上，是不是 bug？ | 根源是浮点加法不满足结合律<br/>三种不一致：同实现随 batch、不同实现、精度格式<br/>一致性四级，每升一级用性能换 | bf16 默认 atol 1e-3、rtol 1.6e-2；`rms_norm` 的 float16 放宽到 atol 1e-2<br/>`rms_norm` kernel 线程上限 1024 或 256（hidden 4096、bf16 时实际 512 或 256 个线程）<br/>Hopper 上 1 KiB cuBLASLt workspace 关 split-K，但线性层仍要换成 Triton 的矩阵乘<br/>逐位相同慢 2.4 到 2.9 倍<br/>fp32 `log_softmax` 拿 fp32 参考比，正确的 kernel 也有 39 万个元素判失败 |
| [08 调优配置与性能回归](/tuning-configs-and-performance-regression.html) | 线上是不是最快？会不会悄悄变慢？ | 调优配置是 kernel 的一部分却分开存放<br/>缺了只打一条警告，kernel 改了旧配置照样加载<br/>四种选择策略；vLLM 的回归基准要人跑、要人看，自己可以立一道性能门禁 | 369 个 JSON、34 种 GPU 型号<br/>18 个 batch × 1920 个组合<br/>94 个文件带 `triton_version` 却被丢掉<br/>9 个文件名拼不出<br/>M = 16 时 1120 个程序块、896 个有活，每块 25% 是真 token<br/>H100 上 Mixtral 的文件没动，`fused_moe_kernel` 改了 35 次<br/>门禁的两个例子：SGLang 单边界限 2660 token/s，Megatron-LM 上下 5% |
| [09 依赖、构建与交付](/dependencies-build-and-delivery.html) | 一个 kernel 改动怎样到达用户的 GPU？ | 二进制从三处来，外部库有三种接入方式<br/>一个 `.so` 要和 Python、libtorch、CUDA 对齐<br/>JIT 与 AOT 不是二选一<br/>架构列表决定体积 | 8 个 `external_projects`：7 个自己组织、1 个钉上游<br/>vLLM 钉 0.7.6.post1，SGLang 钉 0.7.7<br/>wheel 从 320.8 降到 204.9 MiB，CI 卡 500 MiB<br/>DeepGEMM 五份 `.so` 合成一份<br/>每个架构的 SASS 平均 6.5 MiB；FA2 只编 8.0<br/>FlashInfer 0.7.6 让启动多编约 13.5 分钟 |
| [10 算子的准入与生命周期](/operator-admission-and-lifecycle.html) | 新算子过哪些关口，什么时候删？ | 提议 → 实验 → 默认 → 弃用 → 删除<br/>正确性由 CI 签字，性能靠人<br/>进默认的成本在证据，不在代码<br/>删除沿引用链倒着拆 | PyTorch `core` 193 个条目、164 个算子<br/>进 vLLM 的三种接法：平台分支、条件函数、编译 pass<br/>FlashInfer 采样：默认 → 撤回 → 再默认<br/>弃用三段：标弃用、默认关、再删<br/>PagedAttention 2026-07-02 删除<br/>`gptq_marlin_24`：2024-05 准入，v0.14 默认报错，v0.16.0 删除<br/>`torch.cholesky`：v1.9 弃用，v2.14.0 删除 |
| [11 多硬件生态的形态与兼容](/multi-hardware-ecosystems-and-compatibility.html) | 新卡的工作落在哪层？怎样同时兼容几种生态？ | 一份契约 + 开放的登记簿 + 平台给的默认选择<br/>登记了不等于会走到：`custom_ops` 是总开关<br/>attention 没有参考实现，必须由平台提供；LoRA 与 MoE 默认也不可用<br/>CPU 回退是数量级代价 | `PrivateUse1` 最小 12 个算子<br/>低比特 9 种格式、110 个条目、85 个类<br/>8192 token 时 RMSNorm 全退 CPU 每步约 1.1 s<br/>PyTorch v2.14.0 的 hipify 映射五张表共 3404 条<br/>`register_linear_kernel` 认 8 种类型，9 张候选表里只有一张插件进不去 |
| [12 一个理想的算子选择层](/an-ideal-operator-selection-layer.html) | 一个算子层该统一什么、该分开什么？ | 主张：做决定的时间点不统一，契约、选择协议、树外登记三项统一<br/>主张：头部模型可以绕开选择点，不可以绕开契约<br/>拿低比特线性层的候选表改过一遍：默认选择不变，能查理由、排顺序<br/>排第一的反对意见：选择协议落地时容易长成一层新抽象，所以第一步只挑三处小改动 | 绑的东西四类：持久布局、本步属性、图的形状、什么都不绑；另有层类型（SSM 的后端）、常驻缓冲区（`GemmRsAr` 的模式）两种只定一次的<br/>能力声明五种形式；覆盖入口分在五个配置类、`additional_config` 和环境变量里<br/>v0.35.0：48 个类登记为 `CustomOp`，共 45 个名字；vLLM IR 5 个算子<br/>树外入口十三个、四种形式<br/>20 个模型 37 个厂商子目录<br/>给 W4A16 加解量化兜底，权重访存下限约为原生 kernel 的 8.8 倍 |

Table: 各篇的核心问题、结论与必记

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、逐篇回顾](#二逐篇回顾) | 每篇的核心问题（照抄总纲的分章导读）、结论、必记、常见误解 |
| [三、贯穿全系列的几条线](#三贯穿全系列的几条线) | 总纲的三条线索：锚点线、RMSNorm 线、判据线，以及概念表 |
| [四、常见误区](#四常见误区) | 常见误区与事实 |
| [五、通关自测](#五通关自测) | A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 7 题、D RMSNorm 通关任务、E 掌握判据 |
| [六、下一步](#六下一步) | 相邻但没讲的主题，以及本系列在地图上的位置 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 推理侧算子

**核心问题**：推理算子比「一个前向 kernel」多出什么？一个 8B 模型在 H100 上做 decode，batch 为 64 时投影 GEMM 的算术强度是多少，为什么 prefill 和 decode 能用同一个 cuBLAS 调用、却要分开捕获 CUDA Graph？推理算子比前向 kernel 多出的五类契约，各是为了什么？

**结论**：prefill 与 decode 调用的库几乎一样，差在形状；形状决定一个算子受算力还是带宽限制，也决定它怎样被录进 CUDA Graph。GEMM 的算术强度 = $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 远小于 K、N 时接近 M。batch 64 时 `down_proj`（K = 14336、N = 4096）是 62.7 FLOP/B，五个投影都在 62 到 63 之间，远低于拐点 295，带宽受限；8192 token 的 prefill 是 2294，算力受限。两者能用同一个调用，是因为 vLLM 在 CUDA 上对未量化线性层一律调用 `F.linear`，按形状挑 kernel 是 cuBLAS 内部的事。CUDA Graph 却要固定 kernel、参数、地址和形状：纯 decode 按请求数补齐后录整张图，含 prefill 的 batch 默认分段捕获、KV 写入与 attention 留在图外，token 数超过最大捕获大小 512 不用图。五类契约各对应推理的一个特点：输出预分配，让调用者决定输出放在哪、地址在重放时不变；跨步的持久状态（原地写 KV cache），不重算已处理 token 的 K、V；低比特权重格式，在带宽受限的 decode 上少读字节；采样，「对」按分布定义；可被 CUDA Graph 捕获，省掉 decode 每步三百多次 kernel 启动的 CPU 开销。前四类训练不需要；CUDA Graph 训练也用，推理多出来的是补齐和分段。每一类算子怎样实现、怎样接进引擎，在《算子开发》对应的文章里。

**必记**：

- 算子（operator / op）定义操作的契约，图节点是一次调用，GPU kernel 是设备上执行的函数。默认配置下一步推理的 kernel 来自五处：cuBLAS、Inductor 生成的 Triton kernel、vLLM 自己的 kernel、vLLM 维护的 FlashAttention 分支、FlashInfer。
- 全部投影读一遍 15.0 GB 权重至少 4.48 ms；batch 从 64 涨到 128，这个下限不变，每个 token 摊到的时间从 70 µs 降到 35 µs；越过拐点要 M 在 319 到 345 之间。
- H100 上 prefill 与 decode 是同一次 `flash_attn_varlen_func`，差在 `cu_seqlens_q`、`seqused_k`、`block_table`；decode attention 的算术强度 = 4，与 batch 无关；64 个请求、各 2048 个 token 上下文的 decode 步读 KV 17.2 GB，比读权重的 15.0 GB 还多。
- KV 写入用 `slot_mapping`，读取用 `block_table`；slot 号 = 块号 × 块大小 + 块内偏移（v0.35.0 默认块大小 64），补齐行写 -1、`reshape_and_cache_flash` 见 -1 跳过。
- 两卡 all-reduce 一步 65 次：decode 512 KiB、8K prefill 64 MiB；开编译时都融进 FlashInfer 的 `allreduce_fusion`（上限 64 MiB = 8192 token）；不开编译时 FlashInfer 单独的 all-reduce 上限也是 64 MiB，两步都由它接。四卡时依次是 FlashInfer（不超过 2 MiB）→ custom all-reduce（小于 8 MiB）→ 对称内存（不超过 32 MiB）→ NCCL。
- 组大小 128 的 4 bit 权重每个摊 4.125 bit，15.0 GB 变成 3.87 GB，读权重的下限 1.15 ms；显存里的权重格式属于选中的 kernel，换 kernel 要重新重排。
- vLLM 默认按 51 个 token 数捕获 CUDA Graph，最大 512；50 个请求的 decode 步补齐到 56。

**常见误解**：「prefill 与 decode 是两套算子」——调用的是同一组，差在形状；同一次 `F.linear` 里 cuBLAS 可能按形状换 kernel，引擎这一侧唯一不同的选择是 CUDA Graph。另一个：「logits 对每个 token 都算」——只对每个请求的最后一个 token 算，prefill 步 `lm_head` 的 M 是请求数。

原文：[《推理侧算子》](/inference-side-operators.html)。

### 2. 训练侧算子

**核心问题**：训练算子比「一个前向 kernel」多出什么，换一种做法又会变什么？Llama 3 8B、seq 8192、bf16 训练时，SwiGLU 一层为反向保存多少字节，有哪些办法省，各花什么代价？换成 Megatron-LM + TE，哪些算子换了实现，换来什么、付出什么？

**结论**：训练算子多出来的都是状态：反向要用的前向张量、重计算要用的随机数状态活到本步反向，优化器的矩和 FP8 的 scale 跨迭代、随 checkpoint 跨任务。SwiGLU 一段逐算子执行时存三个 [8192, 14336] 的 bf16 张量：`gate`、`silu(gate)`、`up`，各 224 MiB，一层 672 MiB，32 层在前向刚结束时叠到 21 GiB。编译这一段（torchtitan 默认），`silu(gate)` 改在反向里重算，一层 448 MiB，32 层 14 GiB。再往下省有三类办法。不存、用时重算：连 `w13` 的输出也不存，代价是多算约 18% 的投影 GEMM，并要求这一段能重放。搬到 CPU：走 PCIe，搬的时间约是前向计算的两倍，藏不进去。换格式：要自己写反向，Megatron-LM 用 FP8 存输入，224 MiB，代价是梯度带误差。

换掉的有：两处 RMSNorm 并进后面的线性层（TE 的 `TELayerNormColumnParallelLinear`），attention 换成 TE 的 `TEDotProductAttention`，SwiGLU 与交叉熵换成 Megatron 自己的融合算子，优化器依次尝试 TE、Apex、PyTorch 的实现，重计算从按区域切变成按模块切，模型参数从 float32 变成 bf16、旁边另存一份 float32 副本。没换的是矩阵乘和通信的底层，仍是 cuBLAS 一族与 NCCL。换来归一化与 GEMM 的融合、FP8 训练、自己定保存格式；代价是多一个要对齐版本的库，反向的正确性和状态的恢复要框架自己负责。

**必记**：

- 一步训练是前向、反向、优化器三段，梯度累加把前两段重复多次；torchtitan 8 卡时每卡模型状态每个参数 16 字节、约 16.1 GB，不随序列长度变，能动的是保存的激活。
- 逐算子执行存三个 [8192, 14336]，672 MiB 一层、32 层 21 GiB，峰值在前向刚结束时；编译这一段（torchtitan 默认）或换成 Megatron-LM 的 `TritonSwiGLUFunction` 都是 14 GiB，再用 FP8 保存是 7 GiB。
- `derivatives.yaml` 688 条求导规则，公式引用了什么就保存什么；`_fused_rms_norm` 为此多返回 32 KiB 的 `rstd`。
- 同一份保存的张量有三种省法：换格式（FP8）、换位置（CPU 卸载）、不存（重计算）；Megatron 不允许卸载与重计算同时打开。
- 重计算：torchtitan 按区域决定，四档一层保存约 1088 MiB（不重算）、736 MiB（默认，不多算 GEMM）、288 MiB（再重算 `w13`，多算约 18%）、64 MiB（整层，多算约 33%）；被重算的一段要能重放，随机算子从 [RNG](# "tip: random number generator，随机数生成器。") tracker 取随机数，FP8 要暂存第一遍的 scale。
- 参数与两个矩用 float32 存：bf16 在 1.0 附近一格约 0.0078，一次 0.0003 的更新被舍入掉。优化器退到 PyTorch 时是 foreach（80 B / 参数，fused 是 28 B），`--use-precision-aware-optimizer` 抛 `RuntimeError`（同时打开 `optimizer_cpu_offload` 时例外）。Megatron-LM 的参数是 bf16，更新加在 float32 副本上：每步加 0.0003，第 14 步 bf16 才从 1.0 跳到 1.0078125。
- TE delayed scaling 的状态每个线性层前向 [1024, 3]、反向 [1024, 2]，每层约 80 KiB，经 `get_extra_state` 进 checkpoint；丢了它，恢复后第一步用 scale 1。

**常见误解**：「Megatron 的 SwiGLU 没装 Triton 时用 `torch.compile` 生成的 kernel，所以属于框架层」——定义由 Megatron 维护、随它发版，属于引擎专属层，生成方式只是工具链。另一个：「FP8 保存只省显存、没有代价」——它没有 scale，饱和与下溢会进梯度。

原文：[《训练侧算子》](/training-side-operators.html)。

### 3. 训练算子与推理算子的对比

**核心问题**：训练和推理的算子是不是分开的？在哪几处共享、在哪几处分叉，为什么？

**结论**：契约是一套，kernel 大多是两套。共享的有：同一套 schema 与数学语义（2585 条定义，训练多用 209 条名字带 `backward` 的定义和 688 条求导规则），用 PyTorch 原语写的参考实现，编译器的前端与代码生成，cuBLAS 的 GEMM，FlashAttention 一族，NCCL。分叉大多来自两个根源：要不要反向，决定契约形式（返回新张量还是预分配输出）、保存什么、融合边界和验收；M 多大、变不变，决定瓶颈在算力还是带宽（`gate_up` 训练 2493、decode 62.9，拐点 295，相差 40 倍）、CUDA Graph 录一张还是一组。权重的格式两个根源都有份：训练要更新，主参数用 float32；推理只读，decode 又缺带宽，所以能降到 4 bit。推不出的有三样：KV cache 与分页、采样来自逐个 token 生成，库来源是各家的分层选择。组织上契约、参考实现与测试共用一套，kernel 按负载分组。

**必记**：

- 同一个 SwiGLU：Megatron 的 `TritonSwiGLUFunction` 返回新张量、存 448 MiB 到反向；vLLM 的 `silu_and_mul(Tensor! result, Tensor input) -> ()` 由调用者分配输出、什么都不存。
- prefill 把两个根源分开：它的 M 和训练一样是 8192，GEMM 同样是 2493，算力受限；签名、保存、GEMM 次数却和 decode 一样，因为没有反向。
- 训练的 dgrad、wgrad 与前向用同样三个维度，算术强度都是 2493，一层投影是前向的 3 倍计算量且全部算力受限；attention 训练约 3277（按最少读写量算）、decode 4。
- 瓶颈相反：训练靠 FP8 Tensor Core 提算力，靠融合、FP8 保存、重计算省显存；decode 靠低比特少读字节，靠攒 batch、CUDA Graph、split-KV 补利用率。
- CUDA Graph 两边都用：torchtitan 默认把一次更新的前向 + 反向录成一张、形状不许变；vLLM 按 51 个 token 数各录一张并补齐。补齐行不能有副作用、输出要预先分配，这两条是推理独有的。
- 确定性是两种问题：训练要两次运行相同（难点在反向），推理要批不变（难点在 split-K、split-KV）。
- 实现分离的代价是训推不一致：同一个 RMSNorm，PyTorch 的 kernel 舍入一次得 1.8671875，vLLM 的参考实现舍入两次得 1.859375，差 bf16 的一格，都在容忍度内。

**常见误解**：「训练和推理的算子是两套，应该各管各的」——契约也分两套，训推不一致就没有基准可比。另一个：「kernel 只留一套最省事」——瓶颈相反，一套 kernel 两边都不最优。再一个：「分叉都是形状造成的」——prefill 的形状和训练一样，签名照样不同。

原文：[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)。

### 4. 算子库的分层与归属

**核心问题**：算子库分几层，每层由谁维护、按什么节奏发版，团队之间的契约签在哪一层？两个锚点表里的每一格，分别属于哪一层、由谁维护？框架团队要求 kernel 团队承诺性能，这个承诺应该写在哪一层、用什么验收？

**结论**：四层，按作用范围从大到小：硬件厂商库（cuBLAS、cuDNN、NCCL，NVIDIA 维护，NCCL 约 14 周一个小版本，二进制交付）；独立领域库（FlashInfer、FlashAttention、DeepGEMM、TE，领域团队或社区维护，FlashInfer 约 1.5 周、TE 约 4 周一版，自己的 wheel 或被上层按 commit 编进二进制）；框架与编译器（PyTorch 的 ATen、SDPA、FlexAttention、Inductor，PyTorch 团队维护，约 8 周一版）；引擎专属（vLLM 的 `csrc`、SGLang 的 `sglang-kernel`、Megatron-LM 的 `fusions`，随引擎 2 周出头一版）。写 kernel 的工具链（CUTLASS、Triton、CuTe DSL）与分层正交。依赖只指向作用范围更大的层。契约按边界签成不同形式：厂商库与框架之间是 C ABI 加精确的 wheel 版本（PyTorch 2.14.0 钉 `nvidia-nccl-cu13==2.30.7`）；领域库与上层之间是 Python API 加版本约束（vLLM 钉 `flashinfer-python==0.7.6.post1`，Megatron-LM 用 142 处 `is_te_min_version` 探测）；框架与引擎之间是精确的 `torch==` 加算子 schema 与 stable ABI 审计。正确性与性能的承诺签在算子契约这一层。

推理表（vLLM v0.35.0，H100，默认 `-O2`，TP=2，融合 pass 已启用且编译区间上界不超过融合上限）：投影的 cuBLAS、logits 汇集的 NCCL 属厂商库（NVIDIA）；attention 的 FlashAttention 分支（vLLM 组织维护、随 vLLM wheel 交付）、all-reduce 连同加残差和 RMSNorm 的 FlashInfer 融合 kernel、FlashInfer 的 top-k / top-p 采样属独立领域库；嵌入的 ATen kernel、Inductor 生成的 RoPE 与 SiluAndMul 属框架与编译器（PyTorch）；KV 写入 `reshape_and_cache_flash` 属引擎专属（vLLM）。`--enforce-eager` 时 RoPE、RMSNorm、SiluAndMul 都换成 vLLM 自己的 kernel，all-reduce 仍由 FlashInfer 做，只是不再和 RMSNorm 融合；TP=1 时没有 all-reduce，RMSNorm 由 Inductor 生成。训练表：torchtitan 的归一化、激活、损失、优化器都在框架层，投影与通信在厂商层，attention 由框架调 cuDNN 或自带的 FlashAttention；Megatron-LM 的归一化加投影、attention、优化器前两级（TE、Apex）在领域库，SwiGLU 与 `fused_vocab_parallel_cross_entropy` 在引擎专属层，通信在厂商层。

写在算子契约这一层，由框架一方持有：schema、PyTorch 原生的参考实现、按数据类型的容忍度、来自真实模型的形状集合，再加指定的硬件、性能基线与退化阈值；kernel 团队交付的任何实现都在这份契约上由测试与回归体系自动验收。不写在某个 kernel 的实现细节里，因为那样无法对比、无法自动验收、换实现就丢。vLLM v0.35.0 的 `bench_ir_ops.py` 已有各实现的对比和 189 组形状，但缺硬件约定、阈值，也不进 CI，还不构成承诺。

**必记**：

- 分层看 kernel 的接口由谁定义、给多大范围用，不看技术栈，也不看编在哪个 wheel（那只决定修复怎样到用户）；依赖只指向作用范围更大的层；CUTLASS 每层都用、各钉各的，运行期消费的 `nvidia-cutlass-dsl` 一个环境只能一个版本。
- 一个库以哪种 kernel 语言为主，按层定（本系列的归纳）：先查外部库有没有现成的；要写时，引擎的小算子用 Triton、热点用 CUTLASS 或 CuTe DSL，领域库集中在能榨干硬件的写法，训练框架和模型仓库默认只写 PyTorch 原语。
- 归属按调用点和配置说：H100 上 TP=2 且融合 pass 启用、编译区间上界不超过融合上限时，有 64 处带残差与 1 处无残差的 FlashInfer 融合候选；TP=1 由 Inductor 生成，`--enforce-eager` 则默认用 vLLM 自己的 kernel。
- NCCL 2.30.7（2026-06-04）经 PyTorch 2.14.0（隔 84 天）、vLLM v0.33.0（再隔 65 天）两次钉版本，149 天后才第一次进 vLLM；到 v0.35.0 已发布 186 天。一处修复合入引擎最晚 23 天到用户，FlashInfer 38 天，PyTorch 127 天，NCCL 309 天，所以先在离用户最近的一层止血。
- 层间契约四种形式：精确的 wheel 版本、版本范围加运行时探测、C ABI（pynccl）、算子 schema 与 Python API。
- `bench_ir_ops.py` 有各实现的对比和 189 组形状，但缺硬件约定、阈值，不进 CI，还不是承诺。

**常见误解**：「用 Triton 写的就属于编译器层」——层由谁维护定义决定。另一个：「领域库可以自己声明 NCCL 下限」——`torch` 的 wheel 把 NCCL 钉死，再加下限会让依赖无解，只能在运行时探测。

原文：[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)。

### 5. 算子的放置判据

**核心问题**：一个新写的高性能算子，应该留在引擎里、放进独立的算子库、交给编译器，还是推给硬件厂商？`reshape_and_cache` 为什么留在 vLLM 里，而 FP8 block GEMM 可以交给 DeepGEMM？用六条判据逐条说明。

**结论**：先看与引擎私有状态的耦合：把 schema 的每个参数追到产出它的地方，参数里有引擎定义的格式（KV 布局、`slot_mapping` 的 -1 约定、KV 存储类型、进程组与 CUDA Graph 地址登记、每个请求的随机数生成器），而且拆不出来的，留在引擎。没有私有状态，或者无状态的核心能拆出来、状态与翻译层留在引擎的，再依次看：契约还在变的先在引擎里迭代；契约稳定、编译器从原语生成就够快的交给框架与编译器（RMSNorm）；要手写、只有一个引擎需要的留在引擎；多个框架都需要的进独立领域库（FP8 块量化 GEMM、decode attention、top-k / top-p 采样 kernel）；语义是多年不变的行业标准原语的进硬件厂商库（bf16 GEMM、NCCL）。发版节奏与维护归属决定落到下层之后引擎钉版本、钉提交还是维护分支。

六条逐条：状态耦合，`reshape_and_cache_flash` 的八个参数里六个来自 vLLM 的私有结构（后端定义的 KV 布局、由调度器块号算出并用 -1 表示跳过的 `slot_mapping`、23 种取值的 `kv_cache_dtype`、`Attention` 层的 scale 缓冲区），DeepGEMM `fp8_gemm_nt` 的参数只有激活、权重、各自的 scale 和输出；跨框架复用，KV 写入只有 vLLM 用（SGLang 用自己的 `store_cache`，FlashInfer 的 `append_paged_kv_cache` 两个引擎都不用），DeepGEMM 被 vLLM、SGLang 和 FlashInfer 的 MoE 专家并行后端调用；算法收敛，vLLM 的 KV 存储类型从 v0.10.0 的 5 种变成 v0.35.0 的 23 种，FP8 块量化的契约固定为 1 × 128 激活分组、128 × 128 权重分块；硬件亲和，KV 写入是带宽受限的拷贝，DeepGEMM 按 `9.0a`、`10.0f`、`12.0f` 分别编译；发版节奏，KV 写入要跟着新 KV 格式随 vLLM 两周多一版，FP8 GEMM 契约稳定，按提交钉住即可；维护归属，KV 格式的不变量只有 vLLM 能测，DeepGEMM 由 DeepSeek 的仓库维护。所以前者是引擎专属，后者是独立领域库；交出去的只是 kernel，分组检查、按模型排除、权重布局转换仍在 vLLM 里。

**必记**：

- 判据冲突时以状态耦合为准：私有格式跨层的接口代价最高，格式由写它的算子定义（vLLM 用 -1、SGLang 用预留的 0 号 slot），不变量只有引擎能测。
- 能拆先拆：读状态的 kernel 交给领域库、引擎写翻译层（`block_table` → FlashInfer 的 [CSR](# "tip: compressed sparse row，压缩稀疏行格式：用 indptr、indices 两个数组表示每行有哪些元素。FlashInfer 用它表示每个请求占哪些 KV 块。") 三数组）；状态在初始化时传一次也是拆法（融合 all-reduce 的工作区接收进程组）。
- 七个算子的结论：KV 写入、custom all-reduce 留在引擎；FP8 块量化 GEMM、decode attention 进领域库；RMSNorm 交给框架与编译器；MoE 框架在引擎、专家 GEMM 在领域库；采样 kernel 在领域库、请求状态与回退在引擎。
- 放错层的代价不对称：太高是复制（SGLang 的 custom all-reduce 改编自 vLLM v0.8.2，MoE 配置 369 对 458 个），可以事后下沉；有状态的算子放太低，格式由两个仓库共同拥有，很难收回。拿不准时先放高一层。
- 一个不认识 -1 的写入实现，每个补齐行每步改坏另一个请求 64 KiB 的 KV（Llama 3 8B，TP=2）。

**常见误解**：「硬件亲和度高就该放进厂商库」——custom all-reduce 亲和度很高，仍因状态耦合留在引擎。另一个：「FlashInfer 有 `append_paged_kv_cache`，KV 写入就该用它」——用它就要改用 FlashInfer 定义的格式，两个引擎都不用。

原文：[《算子的放置判据》](/operator-placement-criteria.html)。

### 6. 算子在库之间的流动

**核心问题**：一个算子在什么条件下下沉到更通用的库，引擎什么时候又把外部实现拿回来自己维护？vLLM 对 FlashAttention 一直维护自己的分支，对 DeepGEMM 先钉上游、五个月后也改成了分支，为什么？

**结论**：下沉的条件有四条：复用面大（不止一个引擎要它，如融合 all-reduce + RMSNorm 被 TensorRT-LLM、SGLang、vLLM 使用）；接口能不带引擎私有状态（PagedAttention 的读路径用块表作显式参数，融合 all-reduce 只在创建工作区时传一次进程组）；引擎不再需要频繁改它；库团队能承担 kernel 的回归，引擎保留开关与回退。下沉分三步：库里有了、引擎切过去并保留回退、引擎删掉自己的，到第三步维护负担才真正转移，PagedAttention 从库支持块表到 2026-07-02 删除隔了两年多。引擎把外部实现拿回来的理由是：要上游没有的改动（vLLM FlashAttention 分支的 `cp_world_size`、`s_aux`）、要上游正式版里没有的移植（DeepGEMM）、要按自己的节奏改和回滚、要统一交付方式（stable ABI、包名）；拿回的程度从轻到重是钉上游、维护分支、装好后打补丁、移植进引擎。

FlashAttention 的分支装着 vLLM 持续要改的东西：上游没有的接口参数（DCP 用的 `cp_world_size` 等、attention sink 的 `s_aux`、选 FA2 / FA3 / FA4 的 `fa_version`）、自己的 CMake 构建与安装到 `vllm/vllm_flash_attn` 的包名、PyTorch stable ABI 绑定；v0.35.0 之前一年改了 35 次钉的提交，其中 3 次回滚，分支让它按自己的节奏发版和回滚，代价是与上游同步（最近一次压缩同步 +33942 / −7102 行，分支独有 106 个非合并提交）。DeepGEMM 一开始 vLLM 不改 kernel，钉上游 `nv_dev` 分支上的提交就够，代价是按 Python 版本各构建一份、留在 ABI 白名单上、维护兼容层，这些都忍得住；到 2026-09 上游的 2.8.0 正式版没有带上 `nv_dev` 里的 SM120 移植和 H100 的 paged-MQA 移植，留在原处升不了级、升上去丢功能，vLLM 才在 09-15 改钉自己的分支（正式版加五个提交），10-06 又在分支里把绑定换成一份 abi3。SGLang 更早就维护了换成 TVM FFI 绑定的 `sgl-project/DeepGEMM`。

**必记**：

- 融合 all-reduce + RMSNorm：TensorRT-LLM 的内部 kernel → 2025-06-18 移植进 FlashInfer → SGLang 07-02、vLLM 07-11 接入 → vLLM 2026-02-11 在 `-O2` 下默认打开，前后 215 天。
- PagedAttention 走完三步（2026-07-02 删除 1472 行，ROCm 的一份还在）；custom all-reduce 被复制进 SGLang 与 FlashInfer，没有引擎切过去，是复制不是下沉。
- 跨引擎复用：kernel 一份、接入代码两份，版本不同、各自升级、各自回滚。vLLM 在编译 pass 里替换、默认打开，单机先试 `mnnvl` 后端，建不起来退 `trtllm`；SGLang 在模型层调用，H100 上默认不开，只在 Blackwell 上对名单里的 22 个架构等自动打开（Llama 不在内），H100 单机打开后用 `trtllm`。同一步 token 数，两边可能一个走 one-shot、一个走 two-shot，甚至一边不融合。
- 沉到框架：torchtitan 改用 `nn.RMSNorm`（据 torchtitan 的提交说明，Llama 8B 吞吐 5233 → 5173，约 1.1%），PyTorch v2.9.0 的 `_fused_rms_norm` 让它不改代码就拿到融合 kernel。
- 迁移五步：判断何时迁、接口适配、双实现对拍、切换开关、删除旧实现；旧实现只剩「回退」这一个角色时才能删。迁移后的三类坑：数值不一致、版本错配、静默回退。
- 止血：2026-02-15 发现 DeepSeek V3 NVFP4 上出错，vLLM 对未显式设置的用户关掉默认，02-20 升 FlashInfer 0.6.3 → 0.6.4 后重新打开；前提是引擎留着不融合的路径。

**常见误解**：「库里有了就算下沉了」——引擎没删自己的那份，维护负担没有转移。另一个：「钉上游没有代价」——DeepGEMM 钉上游的 160 天里，绑定逼 vLLM 按 Python 版本各编一份，上游正式版又丢了两处移植，最后还是改成了分支。

原文：[《算子在库之间的流动》](/operators-flowing-between-libraries.html)。

### 7. 数值契约与训推一致

**核心问题**：推理结果和训练结果对不上，什么时候是 bug、什么时候是可以接受的误差？同一个请求单独跑和混在 64 个请求里跑，输出 token 不同，是不是 bug？vLLM 的批不变模式在 Hopper 上已经关掉了 cuBLAS 的 split-K，为什么线性层还要换成自己的矩阵乘？

**结论**：根源是浮点加法不满足结合律，换一种分段求和结果就不同，没有哪个「更对」。按顺序排除三种来源。先固定 batch 组成（或两边都打开批不变模式），排除随 batch 变的差异；再确认两边的精度格式相同，FP8 对 bf16 这类差异有方向、均值不为 0，只能按分布级指标验收；剩下的是实现不同：让两边各自和 fp32 或 fp64 的参考比，都在数据类型的容忍度内就是规约顺序的噪声，超出的一边有 bug，用逐层导出激活找第一个出差的算子。要不要修取决于用途：dense 模型上规约顺序带来的逐 token 差在 1e-4 到 1e-3，RL 可以用重算或截断的重要性采样处理；需要逐位相同时，只能让两边逐算子用同一个 kernel。

同一个请求单独跑与成批跑输出不同，默认配置下不是 bug。vLLM 默认只承诺容忍度级的一致：`rms_norm` 的 CUDA kernel 按 token 数选线程上限 1024 或 256（hidden 4096 时实际 512 或 256 个线程），Triton attention 在请求少、每个请求的 query 都很短（例如全是 decode）时把 KV 切成 16 段，cuBLAS 按形状选不选 split-K，同一个请求的同一行在不同 batch 里按不同顺序规约，末位不同；两个候选 token 的 logit 足够接近时，贪心解码的 argmax 会翻转，之后的输出全部分叉。vLLM 自己的测试 `test_logprobs_without_batch_invariance_should_fail` 要求默认模式下出现这种差异。差得超出容忍度，或者打开 `VLLM_BATCH_INVARIANT=1` 后仍然不同，才是 bug。

批不变模式里线性层要自己换，因为关掉 split-K 还不够。Hopper 上 vLLM 把 `CUBLASLT_WORKSPACE_SIZE` 设成 1 KiB、并以 `(False, False)` 关掉低精度规约与 split-K，cuBLASLt 就选不了跨 CTA 规约的算法；但有些形状（例如很窄的 MoE 路由投影）上，cuBLAS 的结果仍会随 batch 变，gpt-oss-20b 的批不变测试因此全部不过（#35404）。所以非量化线性层和 LM head 不经过 ATen，在所有 CUDA 架构上都直接调用 `linear_batch_invariant`，即 Triton 的 persistent matmul：输出 tile 的大小可以按 M 换，沿 K 的块宽和先后固定。Ampere 上连关 split-K 都靠不住，所以把经过 ATen 的 `mm`、`addmm`、`matmul`、`linear` 也一起换掉。两种架构都替换 `bmm`、`softmax`、`_softmax`、`_log_softmax`、`mean.dim`。

**必记**：

- 容忍度默认表：float16 atol 1e-3、rtol 1e-3，bfloat16 rtol 1.6e-2，float8_e4m3fn 1e-1；`rms_norm` 在 float16 上放宽到 atol 1e-2、rtol 2e-3，理由（32768×16384 这类大形状上规约的舍入累积）写在同一个契约文件里。
- 三种不一致：同实现随 batch 组成、不同实现之间（训练器与推理引擎）、精度格式（FP8 对 bf16 的误差有方向，批不变模式管不了，只能用分布级指标验收）。
- dense 模型上训推之间规约顺序带来的逐 token logprob 差在 1e-4 到 1e-3；逐位相同需要两边逐算子用同一个 kernel（TitanRL 的做法），计算慢 2.4 到 2.9 倍。
- 一致性四级：跨实现逐位相同、同实现批不变、容忍度内、分布一致；框架默认只承诺容忍度级，要哪一级由结果的使用者决定，每一级都要落成一个会失败的检查。

**常见误解**：「批不变就是确定性」——批不变更强：确定性只要求同一输入跑两次相同。另一个：「两边都开了批不变，训推就逐位一致」——两边的 kernel 仍不同，规约顺序本来就不同。

原文：[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)。

### 8. 调优配置与性能回归

**核心问题**：怎样保证线上选到的是最快且正确的实现，并且下个版本不会悄悄变慢？一个新 GPU 型号上线，MoE 层没有对应的调优文件，会发生什么、怎样发现？

**结论**：结果仍然正确，性能可能变差，几乎没有人会注意到。`get_config_file_name` 用 `get_device_name()` 拼出的文件名在 `VLLM_TUNED_CONFIG_FOLDER` 和包内 `configs/` 里都找不到时，`get_moe_configs` 打一条「Using default MoE config. Performance might be sub-optimal! Config file not found at …」的 `warning_once`（每台机器本地编号为 0 的进程打一次），返回空；`try_get_optimal_moe_config` 改用 `get_default_config` 按 M 和 E 的阈值算分块。没有指标、没有异常，JIT 监视器也不管这件事。发现靠读启动日志，或在这块卡上跑基准与别的卡对比；修复是在这块卡上跑 `benchmark_moe.py --tune`，把结果放进 `VLLM_TUNED_CONFIG_FOLDER` 或提交上游。H200 家族是例外：名字里有 `H200` 一段的型号统一读 `NVIDIA_H200` 的文件。

反过来，kernel 改了而调优文件没动：旧配置照样被加载，不报错也不告警。配置文件的名字和内容里都没有 kernel 的版本，唯一的版本信息 `triton_version` 只在 94 个文件里有，而且加载时被 `pop` 丢掉，不做比较。Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 被 35 个提交改过；2026-06 加入的 swap-AB 由分块参数决定是否打开，旧文件的值可能永远关掉新路径（`E=256,N=128` 的 H100 块量化 FP8 文件 18 个键都不满足条件），也可能把没测过的路径打开；2026-10 加入的 TMA 路径则对没写 `USE_TMA` 的旧文件一律打开。是否仍然最优只有重跑 `benchmark_moe.py` 才知道。

保证「一直快」靠选择策略的取舍、一套回归体系和一道性能门禁。vLLM 的两层基准都要手动运行，比较脚本不判失败，它自己的 CI 拦不住变慢；要让变慢的改动合不进来，得给主力用例设门禁：在固定机型上跑，和仓库里存的基线比，慢出阈值就让检查失败。

**必记**：

- 369 个 JSON 覆盖 34 种 GPU 型号；键是 batch 大小，取离 M 最近的键（等距取先遇到的）；文件名里没有隐藏维度、top-k 和 kernel 版本。
- 生成：18 个 batch 大小各测 1920 个组合，共 34560 次测量，必须在目标卡上跑；编译的是 1920 组常量，远少于 34560 次。
- 94 个文件带 `triton_version`，加载时被丢掉；Mixtral 在 H100 上的文件自 2024-03-14 未变，其间 `fused_moe_kernel` 改了 35 次；swap-AB 由旧配置的分块值决定开不开，权重走 TMA 则对没写 `USE_TMA` 的旧文件一律打开；9 个文件名加载器永远拼不出。
- 四种选择策略：静态优先级表、按形状的规则、离线调优表、在线 autotune；只有在线 autotune 把 kernel 源码哈希放进缓存键，过期能被识别。
- 退化定位顺序：后端 → 调优文件命中 → kernel 层对比 → 用 `VLLM_TUNED_CONFIG_FOLDER` 换配置复原。kernel 基准计时 100 次图重放，每次 10 次调用；引擎基准的均值差若明显超过估计波动，先独立复测，再对照可接受的退化比例。
- 性能门禁要定五件事：基线和代码放在一起；按机型分开存；阈值由同一版本重复运行的波动定，再放宽一些；至少拦慢的一边，快出阈值时提醒换基线；换基线要写原因、有人签字。SGLang 在测试里写死单边界限（Mixtral-8x7B、两块卡不低于 2660 token/s，每晚跑），Megatron-LM 按机型存基线文件、取第 5 到 20 步的中位数、上下 5% 都不通过。

**常见误解**：「CI 会拦住性能退化」——MoE 的 CI 只比数值，性能基准手动触发、只给比值。另一个：「改了 kernel，旧调优配置会失效」——离线调优表的键里没有 kernel 信息。再一个：「有了门禁就不用管回归」——门禁只看得见它跑的那几个用例。

原文：[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)。

### 9. 依赖、构建与交付

**核心问题**：一个 kernel 改动从合入到用户能用，中间要经过什么？vLLM 与 SGLang 钉了不同版本的 FlashInfer，意味着什么？引入一个外部算子库时，按 commit 构建、pip 钉版本、运行时接入三种方式各适合什么情况？

**结论**：一个外部 kernel 要在用户的 GPU 上跑起来，要定三件事：版本由谁钉，二进制在什么时候编，编出来的和用户机器上的 Python、PyTorch、CUDA、GPU 架构对不对得上。代价分别是维护负担、首次启动时间和包体积。两个引擎的 PyPI 元数据各写了一个 `==`（vLLM 0.35.0 是 `flashinfer-python==0.7.6.post1`，SGLang 1.0.1 是 `==0.7.7`；`torch` 也差一个小版本），pip 无解，两者不能装进同一个 Python 环境，也不能在一个进程里同时使用。0.7.7 里的修复只有 SGLang 的用户拿到，vLLM 的用户要等下一次改钉版本；FlashInfer 的 JIT 缓存路径带版本号，两边各编各的（SGLang 还把缓存基准目录挪到 `~/.cache/sglang/`）；FlashInfer 改了接口，先升级的一方先改代码，另一方要到下次改钉版本才发现。

三种接入方式：按 commit 从源码构建（vLLM 的 8 个 `external_projects`）适合引擎要改它的代码、要用统一的编译设置与架构列表、或需要的改动还没进上游发布的库，代价是构建时间、wheel 体积和 ABI 都由引擎承担，升级要重编整个 wheel。pip 钉版本（FlashInfer）适合接口稳定、自己发版并负责预编译的库，代价是只能跟上游节奏、一个环境只能一个版本。运行时接入（vLLM 的 `vllm.general_plugins` 插件、SGLang 经 `kernels` 包从 Hugging Face Hub 下载 kernel）适合只有部分部署需要、引擎不想维护的实现，引擎不必发版，代价是兼容性交给部署者，出错时只表现为能力探测失败、静默回退。

**必记**：

- 和算子有关的二进制从三处来：构建时编进 wheel 的（vLLM 0.35.0 的 wheel 204.9 MiB）、安装时 pip 装进来的（FlashInfer 拆成源码包、jit-cache、cubin 三类包）、运行时 JIT 编出来写进磁盘的。
- FlashInfer 先找 jit-cache 里覆盖本机架构的 `.so`，没有才拿文件锁现编到 `~/.cache/flashinfer/<版本>/<架构>/cached_ops`（H100 是 `90a`）；`flashinfer-jit-cache` 故意漏掉一些组合（head_dim 512）。
- 一个 `.so` 要和三样东西对齐：Python（`cp38-abi3`；DeepGEMM 原来的 pybind11 绑定做不成 abi3，要编五份，换掉绑定后只剩一份）、libtorch（`_C_stable_libtorch` 兼容 PyTorch ≥ 2.11）、CUDA 工具包与 GPU 架构。
- 架构列表和模板参数决定体积：`nvcc` 为每个架构编一份机器码；vLLM 靠压缩存放、少编架构、少编模板实例，把 wheel 从 320.8 MiB 降到 204.9 MiB。
- 构建与加载错误按时刻查：构建时是 `nvcc` 与架构列表，导入时是 `undefined symbol`（`.so` 与 libtorch / CPython 不配），调用时是 `no kernel image`（没有这块 GPU 能用的机器码）；最难查的是被吞掉或只打一行日志的导入失败。
- 升 FlashInfer 0.7.4 → 0.7.6：改 `requirements/cuda.txt` 和写死 cubin 名字的 `trtllm_bmm.py`，wheel 不重编，只重建镜像；缓存路径带版本，上线后第一次启动全部重来。0.7.6 新加的专用 MoE 模块不在 jit-cache 里，启动多编约 13.5 分钟，四天后又升到 0.7.6.post1。

**常见误解**：「`pip install vllm` 就带了 FlashInfer 的全部 kernel」——只带源码包，预编译包不在 PyPI 上，没有 `flashinfer-cubin` 又缺 `nvcc` 或 `ninja` 时 `has_flashinfer()` 为假。另一个：「JIT 与 AOT 二选一」——预编译包是 JIT 的缓存预热。

原文：[《依赖、构建与交付》](/dependencies-build-and-delivery.html)。

### 10. 算子的准入与生命周期

**核心问题**：一个新模型带来一个新算子，它要过哪些关口才进入稳定集合，什么时候删？从 Day-0 跑通到进入稳定集合，要依次满足哪些条件？

**结论**：以 vLLM v0.35.0 为准，依次是：一、Day-0：在模型代码里用 PyTorch 原语写出这个计算并跑通，它是语义定义和回退；二、契约：给 kernel 写 schema 并注册，返回张量的要有 Fake 实现，用 `opcheck` 核对；三、接线：在 `CustomOp` 的平台分支、层里的条件函数、编译 pass 三种接法里选一种；四、测试：kernel 按容忍度与参考实现比对，再经过模型的层比一次，并断言真的走到了新 kernel。到这里，默认不选、要显式打开的就是实验状态；五、默认：在目标硬件上量出算子和端到端的收益（贴在 PR 里，不在 CI），由维护者批准，条件函数、平台默认值或优化级别的默认值把它选上，这时才算进入稳定集合。收益清楚、回退现成的 kernel 可以一个 PR 走完，例如 #69135。贯穿例子 `fused_add_rms_norm_static_fp8_quant` 用的是编译 pass：kernel、schema、融合 pass 与测试由 PR #9138 一次带进，它的语义由 pass 里匹配的原语组合给出，启用由 `PassConfig` 的开关决定。进 PyTorch 则要改 `native_functions.yaml`、求导、分解、OpInfo 等十几处，且只有带 `core` 标签才算进入稳定算子集。

删：一个内部实现可以删的条件是：默认路径不用它，任何配置都不再把它换进来，测试和基准都有替代去处。vLLM 的弃用政策不覆盖 kernel，满足条件后可以在一个提交里删掉（CUDA PagedAttention：2025-11-28 最后一个包内调用者消失，2026-07-02 删除，随 v0.25.0 发布）；它对用户可见的开关（环境变量、命令行参数）要走三段流水线：标弃用并写明删除版本、下一个小版本默认关闭、再下一个小版本删除，补丁版本不许删。例如量化方案 `gptq_marlin_24`：2024-05 随 #4790 进入，2026-01 的 #31688 让它在 v0.14.0、v0.15.0 默认报错（`--allow-deprecated-quantization` 可重新打开），#32688 删除，随 v0.16.0 发布；它没有替代 kernel，调用方的迁移就是换不带稀疏的模型。删的时候沿准入链倒着拆：Python 包装、schema 与注册、C++ 声明、kernel 源文件、`CMakeLists.txt` 里的源文件条目，测试与基准改写或删除。PyTorch 删一个 ATen 算子还要在兼容性检查的 allowlist 里加带日期的豁免，非 core 算子要声明「不是 core」，core 算子不能豁免。`torch.cholesky` 是一例：v1.9 起警告里写好替换写法，v2.14.0 删除，allowlist 加两条永久豁免，并留一个只会报错、给出迁移说明的同名函数。

**必记**：

- 五个状态：提议 → 实验 → 默认 → 弃用 → 删除；实验这一关几乎全自动，进默认靠基准和人，弃用和删除靠政策和判断。
- 稳定集合两种：PyTorch 是带 `core` 标签的 193 个条目（去掉重载 164 个算子），一份不许破坏的接口承诺；vLLM 是不配置就会走到的那组 kernel，由条件函数、平台分支和各优化级别默认打开的 pass 决定，改一行就换。
- 进 vLLM 有三种接法：`CustomOp` 的平台分支、层里的条件函数、编译 pass。PR #69135（GDN prefill）用第二种：8 个文件一条链，两层测试，并断言真的走到了新 kernel；算子快 3 倍，端到端快 2%。
- 从实验到默认，代码上只改一行，成本在证据。FlashInfer 采样第一次只凭「更快」进默认（2024-12），2025-10 因非法内存访问撤回，2026-04 附上根因、异常输入检查和两种设置都跑的 CI 才放回去。能撤回，是因为原来的分步采样一直没有删。
- 自动检查管「对不对」：DCO 与 pre-commit、`tests/kernels/` 的容忍度比对、`opcheck`；性能基准不在 CI 里，靠作者贴数据、评审者判断。
- vLLM IR 自己的弃用（PR #63371，2026-10-23）：先让 `--ir-op-priority` 打警告、功能不变；后续按「IR 算子迁回 `CustomOp` 分发 → 改写融合 pass 的模式 → 删 `vllm/ir`」的顺序拆。警告里写的删除版本是 v0.34.0，v0.35.0 里参数和代码都还在。
- 贯穿例子 `fused_add_rms_norm_static_fp8_quant`：2024-11 随 PR #9138 进入，默认配置下被 Inductor 的融合取代，只在 `rms_norm` 或 `quant_fp8` 用手写 kernel 时启用，还有调用者，不能删。
- CUDA PagedAttention：最后一个包内调用者 2025-11-28 消失，2026-07-02 删除（随 v0.25.0 发布），中间七个月靠 `CMakeLists.txt`、测试和基准「活着」。
- PyTorch 删 ATen 算子要在兼容性检查的 allowlist 里加带日期的豁免，非 core 要用第四个元素声明，core 算子不能豁免。

**常见误解**：「没人调用的 kernel 会自然消失」——测试和基准也是调用者，会让它一直被编译和测试。另一个：「弃用政策保护所有东西」——vLLM 的政策只管用户可见的开关，不管 kernel。

原文：[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)。

### 11. 多硬件生态的形态与兼容

**核心问题**：新硬件的适配工作应该落在哪一层，面对算子分布形态不同的几种生态，框架怎样同时兼容？接入一块新的加速卡，按本系列的分层，哪些工作落在插件里，哪些绝不该碰框架核心？

**结论**：插件里有四类：PyTorch 侧的设备扩展（`PrivateUse1` 的运行时注册、ATen 算子的设备实现、CPU 回退及其黑名单、`torch.distributed` 进程组后端，经 `torch.backends` 组自动加载）；vLLM 的平台类（`PlatformEnum.OOT`、`device_type`、`dispatch_key`、worker、通信类，经 `vllm.platform_plugins` 组发现）；算子实现与默认选择（`register_oot` 登记的 `CustomOp` 与 `PluggableLayer` 子类、`apply_config_platform_defaults` 里定的默认开关、`get_attn_backend_cls` 返回的 attention 后端、`register_linear_kernel` 登记的低比特 kernel，经 `vllm.general_plugins` 组登记）；覆盖矩阵里的缺口与回退定义（哪些格子走参考实现、哪些报错）。不该碰的：层的参考实现、模型代码、调度器与 KV cache 管理、其他平台的平台类。需要改模型代码才能跑起来，说明那个算子的选择层没有分出来。

用一份硬件无关的契约加开放的登记簿加平台给的默认选择。契约与参考实现（`CustomOp.forward_native`、PyTorch 的组合实现）只有一份，同时是正确性基准和任何平台的保底；实现的登记簿（`register_oot`、attention 的 `register_backend`、`register_linear_kernel`、`TORCH_LIBRARY_IMPL`）不关心实现来自主仓库、厂商库、外部 kernel 包还是插件；默认顺序由平台对象给出，部署者可以覆盖。四种形态由此对接：CUDA 的实现来自 vLLM `csrc/` 与第三方领域库，ROCm 的来自 `csrc/rocm/` 与厂商的 AITER，XPU 的来自外部包 `vllm_xpu_kernels` 注册的同名算子，TPU 和插件连平台类都在外部。框架按能力查询（`supports_fp8()` 等）而不按名字判断，每个缺口要么有必定成功的兜底，要么尽早报错。

**必记**：

- `PrivateUse1` 先实现 12 个分配、视图与拷贝算子，其余先拆组合实现、再退回 CPU；视图算子不能回退。
- 插件优先于内置平台，同时只能激活一个插件；`_enum` 是 `OOT`，框架判断不出是哪块卡。
- `CustomOp` 不覆盖时走参考实现；attention 与低比特线性层不覆盖时报错（attention 没有参考实现）。
- 新卡换上自己的 RMSNorm 要做两件事：写子类、覆盖 `forward_oot`、用 `@RMSNorm.register_oot` 登记；确认 `custom_ops` 开着。用 Inductor 编译时默认 `none`，其他情况默认 `all`；单独打开要写类名 `+RMSNorm`，写 `+rms_norm` 对不上。
- ROCm 在开 CUDA Graph、`VLLM_ROCM_USE_AITER` 与 `VLLM_ROCM_USE_AITER_RMSNORM` 为真且不是 gfx90a 时，`rms_norm` 先用 AITER 的实现。
- 四条回退（代价按字节数估算）：参考实现、模拟实现、组合实现是倍数级代价（NVFP4 模拟约 8 倍），`cpu_fallback` 是数量级代价（8192 token 时一次 RMSNorm 光拷贝约 17 ms、每步约 1.1 s）。
- LoRA 与 MoE 默认不可用：LoRA 返回只用 PyTorch 原语的 `PunicaWrapperCPU` 就能跑；FP8 的 MoE 用 `get_moe_backends` 接专家类；不量化的 MoE 没有入口，要整个换掉，而且到第一次前向才报错。
- hipify 改得了名字，改不了 warp 宽度：写死 32 的规约在 64 线程的 wavefront 上只加了一半，RMSNorm 输出偏大 41%，不报错。
- 验收三件事：登记对了、真被选中、算得对；树内的 RMSNorm 测试在插件平台上跳过，插件要自己写。
- 兼容的成本是乘出来的：低比特 9 种格式 × 4 个平台、110 个条目、85 个类；主流水线 308 个步骤，其中 236 个在 AMD 上再跑一遍，插件平台的真机测试只有一个 soft fail 的步骤。

**常见误解**：「新卡要跑 vLLM 得改模型代码」——改的是插件里的四类扩展点，模型代码不动。另一个：「缺算子就退 CPU，能跑就行」——每层都调的算子退 CPU，一步慢到秒级。

原文：[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)。

### 12. 一个理想的算子选择层

**核心问题**：照前面核实过的现状，一个算子层该怎样组织？vLLM v0.35.0 里选实现的机制有十来套，它们之间的差异，哪些是算子本身决定的，哪些只是各写各的？从零设计一个覆盖全部算子的算子层，该统一什么、该分开什么？

**结论**：这一篇的结论分两半，前一半是事实，后一半是主张。事实：现状里的差异分两类。必然的是做决定的时间点，由实现绑了什么决定：绑持久布局的（低比特线性层的 kernel、attention 后端、MoE 的专家实现）最晚在构造或加载时定且只定一次，线性注意力与 SSM 的后端随层类型定，绑本步属性的（all-reduce、通信与 GEMM 的重叠、采样、MoE 的分块参数、LoRA 的编号表、SSM 的 decode kernel）最早到调用时才能定，绑图的形状的融合 pass 在编译时定，什么都不绑的（`CustomOp`、vLLM IR、LoRA 的 wrapper）任选；候选共用一份布局或状态时可以晚定、分步定；它还带出四项差异：有没有兜底、能力检查拆不拆开、没选中的候选要不要常驻、用日志还是计数观测。偶然的是同一件事的不同写法：候选怎样登记、能力声明返回什么、覆盖入口放在哪、选中了谁记在哪、成功时留不留拒绝理由、指定的实现不满足时告警退回还是报错。vLLM IR 是曾经有过的一次统一：换来登记了就进比对、部署者能排顺序，付出调用路径多一层、一批 pass 和 9 个跟着它写的融合文件；被选的小算子融进别的算子以后，收益没了，成本还在。由此得到两条限制：不改变调用路径，不引入新的中间表示和 pass。主张有五条，vLLM v0.35.0 里都没有实现，也没有测量过：主张不做一套管全部算子的选择机制，选择点的个数由绑的东西决定；主张每个算子一份契约（参考语义、判定方式、测试入口）写在算子旁边，登记的实现自动进入比对；主张各选择点共用一种接口形状（候选带理由地声明能力、选择方返回含拒绝理由的记录、记录进同一处、覆盖入口是按选择点命名的有序名单加禁用名单），不共用调用入口；主张树外登记收成加候选、换整个类、换整个模型三种；主张头部模型与长尾模型分轨分的是决定权，头部模型可以不经过选择点，不可以不经过契约。那一篇把主张落到一张真实的表上：照 v0.35.0 的 CUDA 表简化出四个候选、三个层，在 CPU 上把改造前后各跑一遍。默认的选择不变；部署者想先用 Marlin，改造前只能禁掉 Machete，于是只有 Machete 能接的层启动就报错，改造后 Machete 留作后备；候选名拼错，改造前照样选中 Machete，改造后启动就报错；插件能写明排在 Marlin 前面，接住 Machete 接不了的层。插件里有一处算错，选择协议发现不了，契约的比对抓得出来：误差 0.49，上限 0.04。

它自己列了六条弱点，排第一的是：选择协议本身就是一层新抽象，落地时最省事的做法是抽一个公共的选择循环，它离 vLLM IR 那样「一层」只差一个名字，会不会长出自己的配置项、测试目录和 CI 步骤，给不出保证。所以落地第一步只挑三处小改动，不加命令行参数、不改调用路径、都落在上游已经开着的 issue 上：线性层的选择循环把每个候选的拒绝理由随结果返回；选中时把理由打出来，再加进 info 级的汇总表；把其余 MoE oracle 的树外入口打开。

**必记**：

- vLLM v0.35.0 里选 kernel 或实现的机制有十一套，对应十四个选择点：LoRA、线性注意力与 SSM、MoE 各绑两种东西，各分两次定。另有两项和它们正交：`PluggableLayer` 换整个层的类，按硬件分开的模型目录换整个模型。训练侧的三套（PyTorch 与 Megatron-LM 的优化器、Transformer Engine 的 FP8 recipe）在《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)里一起比较。
- 能不能晚定看布局是否相同，不看算子属于哪一类：绑持久布局的三套都没有兜底，给 W4A16 加解量化兜底，`qkv_proj` 一次 decode 调用的权重访存下限约为原生 kernel 的 8.8 倍。
- 偶然的差异：能力声明五种形式（二元组、理由列表、布尔值、调用方判断、没有声明），线性注意力与 SSM 把检查写在层里、一套里混着三种；覆盖入口分在五个配置类、`additional_config` 和环境变量里，能写完整顺序的只有已弃用的 IR；选中了谁，线性层、attention、MoE 专家实现进同一张 info 级的汇总表（`log_layer_backends`），LoRA、GDN prefill 各打一行 info，`CustomOp` 只有 debug；缺的是拒绝理由，线性层选成功时丢弃，attention 打在 debug 日志里；GDN 指定的 kernel 不满足时告警退回，Mamba2 报错。
- v0.35.0 里把层接到各平台实现上的壳有四套：`CustomOp`、vLLM IR（5 个算子，已弃用）、`PluggableLayer`（20 处登记）、`hw_agnostic` 下另一个同名的 `CustomOp`。用 `@CustomOp.register` 登记的共 48 个类、45 个名字，其中 46 个继承前一个 `CustomOp`，2 个继承后一个。
- vLLM IR 在四个评判条件上满足得最多，代价是一次 RMSNorm 调用经过三层选择、多出 3 个 pass 文件，融合目录下 9 个文件引用 IR 算子（8 个融合 pass 和 `matcher_utils.py`）；从 v0.28.0 到 v0.35.0 只从 2 个算子迁到 5 个。它没有尝试统一时间点，它的弃用不能当作「时间点不该统一」的证据。
- 树外插件面对十三个入口、四种形式：低比特线性层九张表缺一张且只能追加到表尾，MoE 九个 oracle 只接了一个，线性注意力与 SSM 层里的 kernel 没有专门的入口，LoRA 只能整个换掉 wrapper，采样没有入口；通信与 GEMM 的融合 kernel 写在头部模型的前向里。
- 选择协议的收益比它的形式窄：LoRA 一个平台一种 wrapper，线性注意力与 SSM 的后端由层类型一对一决定，通信与 GEMM 的重叠写在模型代码里，这几类本来就没有候选表。
- 按硬件分开的模型目录：20 个模型、37 个厂商子目录；两轨能稳定共用的层级是 PyTorch 算子，不是 `vllm/model_executor/layers/` 下的层。
- 上游从 2026-05 到 2026-12 的三件事（融合写回模型代码、拆 vLLM IR、另起隔离的层）都在减少跨越各类算子的公共抽象；同一时期，一类算子内部的公共代码在增加：MoE 的 `MoEKernelOracle.try_backend`、线性层的 `LinearKernelOracle`。

**常见误解**：「各套选择机制不一样，是因为没人统一」——时间点的差异是硬约束，统一不了；没有理由的只是登记、能力声明、覆盖入口、日志这些写法。另一个：「每个算子都有参考语义，就等于每个选择点的表尾都有兜底」——参考语义只承担测试基准的角色，attention 的参考实现需要连续的历史 K、V，放不进分页的 KV cache，当不了运行时的候选。再一个：「有了选择协议就不会选错」——协议只管谁来算，算得对不对要靠契约的比对。

原文：[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)。

## 三、贯穿全系列的几条线

总纲列了三条线索：锚点线、RMSNorm 线、判据线。下面把每条落成一张表，再给一张概念表。

### 1. 锚点线：两张来源表，每篇加一层

一步训练与一步推理的两张来源表（总纲的锚点）在全系列里被反复拿出来，每篇在同一格上加一层：先看契约，再看属于哪一层库、为什么在那里，再看换实现时什么会失效，最后看换一家硬件时由谁提供。

| 锚点表的一格 | 契约（第一部分） | 归属与理由（第二部分） | 换实现时什么会失效（第三部分） | 换一家硬件（第四部分） |
|---|---|---|---|---|
| decode 的投影 GEMM | `F.linear`，M = 64 时 62.7 FLOP/B，带宽受限 | 厂商库 cuBLAS：行业标准原语 | 批不变模式下非量化线性层改走 Triton persistent matmul<br/>低比特时选中 kernel 就重排权重，只能加载时选一次 | ROCm：skinny GEMM、少数形状的 AITER Triton GEMM、其余 hipBLASLt<br/>新卡：`F.linear` 落到 `aten::addmm` 的 `PrivateUse1` 实现，没有就退 CPU |
| attention | 写进调用者预分配的 `output`<br/>按 `block_table` 读分页 KV | 领域库（vLLM 组织维护的 FlashAttention 分支）：读状态的接口能用显式参数表达 | 后端决定 KV cache 形状，构造时选一次<br/>显式指定不可用直接报错<br/>批不变要后端声明支持、KV 不切分 | 没有参考实现：插件不覆盖 `get_attn_backend_cls` 就报错 |
| KV 写入 | `reshape_and_cache_flash` 原地写 `Tensor! key_cache`，`slot_mapping` 用 -1 跳过补齐行 | 引擎专属：八个参数六个来自 vLLM 私有结构 | 新 KV 格式随 vLLM 两周一版（存储类型 5 → 23 种） | 新卡：由插件的 attention 后端的 impl 写，插件自己的 kernel |
| all-reduce + 加残差 + RMSNorm（TP=2） | `rms_norm` 的契约不变，只有融合 pass 启用且编译区间上界不超过融合上限，才替换匹配点 | 领域库 FlashInfer：进程组在创建工作区时传一次，耦合被拆开 | 从接入到默认 215 天<br/>DeepSeek V3 NVFP4 出错时引擎关掉默认，靠保留的不融合路径止血 | ROCm 上 `rms_norm` 优先用 AITER 的实现<br/>新卡：登记 `RMSNorm` 的子类，默认走参考实现 |
| 采样 | 「对」按分布定义，FlashInfer 只保证统计上等价 | kernel 在领域库，请求状态与回退在引擎 | 有显式 seed 的请求让整批改用 vLLM 的实现 | `TopKTopPSampler` 按平台选；新卡走 `forward_native`（`aten::topk`、`softmax`） |
| MoE | 整层大算子，经不透明的 `moe_forward` 调用 | 框架在引擎，专家 GEMM 在领域库 | 调优文件缺失只打警告<br/>kernel 改了旧配置照样加载 | ROCm 上由 AITER 提供<br/>插件平台的未量化 MoE 一律返回 `UnquantizedMoeBackend.OOT`，交给插件 |
| 训练的 SwiGLU | `TritonSwiGLUFunction` 返回新张量，保存 448 MiB（FP8 保存 224 MiB） | 引擎专属（Megatron-LM 的 `fusions`），用 Triton 写还是由 `torch.compile` 生成都不改变归属 | FP8 保存带量化误差进梯度 | — |
| 训练的优化器 | 融合优化器一次更新多个参数张量 | TE、Apex（领域库）→ PyTorch（框架层）三级回退 | 退到最后一级变成 foreach，80 B / 参数，precision-aware 选项报错（同时开 CPU 卸载时例外） | — |

Table: 锚点表的八格在各部分加上的层

**说明**：

1. **同一格的归属会随配置换层**：all-reduce + RMSNorm 那一格，TP=1 时由 Inductor 生成、`--enforce-eager` 时拆成两步，all-reduce 归 FlashInfer，RMSNorm 归 vLLM 自己的 kernel。所以[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)说归属要按调用点和配置说。
2. **「换实现时什么会失效」多半落在活得比进程长的东西上**：编译缓存、调优文件、钉的版本、JIT 缓存。总纲的寿命表把它们列在一起：治理管的就是这几行。
3. **训练侧两格的最后一列是「—」**：[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)以推理为例，只逐平台比较了 Llama 一层推理用到的算子。

### 2. RMSNorm 线：一个算子贯穿全系列

RMSNorm 的契约、登记在它名下的几个实现和开编译时默认走参考实现的原因，在《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)与[《算子的实现路线》](/operator-implementation-routes.html)里。下表从本系列的《推理侧算子》开始。

| 篇 | 这一篇看 RMSNorm 的哪一面 | 必记 |
|---|---|---|
| [《推理侧算子》](/inference-side-operators.html) | 一步推理里它由谁执行 | 开编译由 Inductor 生成，不开编译是 `_C.rms_norm` / `_C.fused_add_rms_norm` |
| [《训练侧算子》](/training-side-operators.html) | 训练要为反向留什么 | `_fused_rms_norm` 多返回 32 KiB 的 `rstd` |
| [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) | 训推为什么逐位不同 | PyTorch 的 kernel 舍入一次，vLLM 的参考实现舍入两次 |
| [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) | 同一个 RMSNorm 落在三层 | TP=2：pass 启用且编译区间上界不超过融合上限时，匹配点走 FlashInfer；未融合由 Inductor 生成，eager 走 vLLM |
| [《算子的放置判据》](/operator-placement-criteria.html) | 应该放在哪一层 | 交给框架与编译器 |
| [《算子在库之间的流动》](/operators-flowing-between-libraries.html) | 下沉到领域库、下沉到框架 | 融合 all-reduce + RMSNorm 215 天<br/>torchtitan 换 `nn.RMSNorm` 约 1.1% |
| [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) | 容忍度与批不变 | float16 放宽到 atol 1e-2<br/>线程上限随 token 数在 1024、256 之间换（hidden 4096、bf16 时实际 512 或 256 个线程） |
| [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) | 一个融合变体的一生 | `fused_add_rms_norm_static_fp8_quant` 被 Inductor 取代但还不能删 |
| [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) | 换一种硬件由谁提供 | ROCm 优先用 AITER；同一份 `layernorm_kernels.cu` 经 hipify 编给 ROCm，规约不能把 warp 宽度写死成 32（GFX9 是 64）<br/>新卡默认走参考实现；登记子类、打开 `custom_ops` 才走自己的 kernel |
| [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) | 契约写在哪、被谁引用 | v0.35.0 里不开编译时一次调用经过 `CustomOp`、IR、Dispatcher 三层选择<br/>同一个 RMSNorm 在两个测试目录里用两套容忍度；头部模型的测试把默认表里的数写成字面量 |

Table: RMSNorm 在各篇里看到的那一面

**说明**：同一个 RMSNorm 在《一个理想的算子选择层》之前的各篇里没有换过契约，换的是实现、选择、层和版本。**契约只写一份**这一条，是它能在 Inductor、FlashInfer、vLLM 的 kernel、AITER、新卡之间换来换去而结果可比的前提；《一个理想的算子选择层》指出这一条在 v0.35.0 里还没有完全落实，并把它列为主张二。

### 3. 判据线：每个决定从提出问题到生态各走一步

| 决定 | 《算子开发》：提出问题 | 第一部分：具体算子 | 第二、三部分：判据 | 在库与库、硬件与硬件之间是否成立 |
|---|---|---|---|---|
| 拆多细 | 不透明算子挡住融合（[《算子的实现路线》](/operator-implementation-routes.html)）<br/>原语与复合算子为主，整层只在 MoE（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)） | `silu_and_mul` 与 `TritonSwiGLUFunction` 两种粒度 | MoE 这个整层算子分两处放：框架留在引擎，专家 GEMM 进领域库（[《算子的放置判据》](/operator-placement-criteria.html)） | 选择层没分出来，新卡就得改模型代码；torchtitan 沉到 `nn.RMSNorm` 时契约不变 |
| 放哪层 | 实现可以来自引擎之外（[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)） | 推理五处来源，训练两种分层 | 四层 + 六条判据，状态耦合优先（[《算子库的分层与归属》](/operator-library-layering-and-ownership.html)、[《算子的放置判据》](/operator-placement-criteria.html)） | 下沉三步、拿回四种程度；ROCm 的领域库层由厂商提供 |
| 谁先谁后 | 有序候选，沿表找第一个能做的<br/>好的选择层四个条件（[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)） | attention 后端按 GPU 选，优化器三级回退 | 四种选择策略（[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)）<br/>改默认要拿出证据：目标硬件计时、异常输入、退回开关（[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)） | 默认顺序由平台对象给出，部署者可覆盖<br/>什么时候选由绑的东西决定，不统一；怎么选的接口形状该统一，这一条是主张（[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)） |
| 承诺到哪一级一致性 | 容忍度表 | RMSNorm 舍入一次对两次；确定性与批不变是两种问题 | 一致性四级（[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)）；承诺签在契约层；正确性由 CI 签字，性能靠人，或者自己立一道性能门禁 | 跨引擎各钉各的版本、各自回滚；主仓库对插件的承诺只到接口 |

Table: 四个决定从《算子开发》到本系列各部分各走的一步

**说明**：总纲说每个问题的答案都是「看情况」，这张表就是「看什么情况」：每一行的「判据」那一格是可以逐条检查的，最后一格说明它在多个库、多家硬件的尺度上仍然成立，只是代价变成了版本错配与按平台乘出来的测试。

### 4. 概念表

契约、参考实现、容忍度、不透明算子、选择层四条件这些词由《算子开发》的[《无状态小算子——RMSNorm、激活与 RoPE》](/stateless-operators-rmsnorm-activation-and-rope.html)、[《算子接入——把 kernel 接进 PyTorch 和 vLLM》](/operator-integration-pytorch-and-vllm.html)、[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)和[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)定义。下表只列它们在本系列里再次用到的地方，以及本系列自己的概念。

| 概念 | 一句话 | 详见 |
|---|---|---|
| 契约 | 名字、schema、可执行的参考语义、按数据类型的容忍度；只写一份，框架持有 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)、[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| `custom_ops` 开关 | 决定每个 `CustomOp` 走平台的 kernel 还是参考实现；用 Inductor 编译时默认全关，其他情况默认全开 | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |
| 融合 pass | 补 Inductor 做不到的三类融合：手写算子、通信、引擎私有状态 | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 算术强度 | $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$，M 小时接近 M；H100 拐点 295 | [《推理侧算子》](/inference-side-operators.html)、[《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 推理五类契约 | 预分配输出、跨步状态、低比特格式、采样、可被 CUDA Graph 捕获；前四类训练不需要，第五类两边都有 | [《推理侧算子》](/inference-side-operators.html) |
| 训练状态 | 保存给反向的张量、RNG 状态、优化器的矩、FP8 scale 与 amax 历史 | [《训练侧算子》](/training-side-operators.html) |
| 两个根源 | 训练与推理的算子为什么不同：要不要反向；M 多大、每步变不变。KV cache、采样、库来源由这两条推不出 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 契约统一、实现分离 | 契约、参考实现、测试共用；kernel 按负载分组 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 四层 | 厂商库、领域库、框架与编译器、引擎专属；按作用范围分，与工具链正交 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| 六条判据 | 状态耦合、跨框架复用、算法收敛、硬件亲和、发版节奏、维护归属；状态耦合优先 | [《算子的放置判据》](/operator-placement-criteria.html) |
| 批不变 | 同一请求在不同 batch 里逐位相同；强于确定性 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html)、[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 一致性四级 | 跨实现逐位相同、同实现批不变、容忍度内、分布一致 | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 调优配置 | kernel 的一部分，分开存放、键里没有 kernel 版本 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| 性能门禁 | 在固定机型上跑固定用例，和仓库里存的基线比，慢出阈值就让检查失败；换基线要有人签字 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html#七性能门禁) |
| 三种接入方式 | 按 commit 构建、pip 钉版本、运行时接入 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html)、[《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| ABI 对齐 | 一个 `.so` 要和三样东西对得上：Python（`abi3`）、libtorch（stable ABI）、CUDA 与 GPU 架构 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) |
| 五个状态 | 提议、实验、默认、弃用、删除 | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) |
| 下沉三步 / 拿回四种程度 | 库里有、引擎切过去、引擎删掉 / 钉上游、维护分支、打补丁、移植 | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 插件四类扩展 | 设备扩展、平台类、算子实现与默认选择、覆盖矩阵与回退 | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |
| 绑什么 | 一个实现正确运行所依赖的、自己之外的东西：持久布局、本步属性、图的形状，或什么都不绑；它决定最早、最晚什么时候能选 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |
| 必然的差异 / 偶然的差异 | 由绑的东西决定、改不了的差异 / 同一件事在各处的不同写法 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |
| 三项底座（主张） | 契约、选择协议、树外登记；做决定的时间点不在其中 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |
| 选择协议（主张） | 候选声明能力、选择方返回记录、记录的去处、覆盖入口四个环节用同一种形状；各选择点仍在自己的时间点选 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |
| 头部模型 / 长尾模型 | 用量最大、按硬件各写一份的少数模型 / 其余的模型，以及头部模型在其他硬件上 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |

Table: 系列概念与对应文章

## 四、常见误区

| 误区 | 事实 | 详见 |
|---|---|---|
| 一个算子就是一个 kernel | 算子有契约；一次调用可以展开成多个 kernel，多次调用也可以融合成一个 kernel | [《推理侧算子》](/inference-side-operators.html) |
| prefill 和 decode 用的是两套算子 | 同一组调用，差在形状；cuBLAS 可能按形状换 kernel，引擎这一侧不同的只有 CUDA Graph | [《推理侧算子》](/inference-side-operators.html) |
| decode 加大 batch 会更慢 | 带宽受限时读权重的下限不变，batch 64 → 128 吞吐接近翻倍 | [《推理侧算子》](/inference-side-operators.html) |
| FP8 保存激活没有代价 | 没有 scale，饱和与下溢的误差进梯度；没装 Triton 时反向还要临时多 448 MiB | [《训练侧算子》](/training-side-operators.html) |
| 训练和推理的算子应该完全分开 | 契约统一、实现分离：契约分两套就没有基准可比 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 训推的算子不同，都是因为形状不同 | 形状只是一个根源；prefill 的 M 和训练一样大，签名和保存照样不同，因为没有反向 | [《训练算子与推理算子的对比》](/training-vs-inference-operators.html) |
| 用 Triton 写的算子就属于编译器层 | 层由谁维护定义决定，生成方式只是工具链 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| kernel 团队的性能承诺写在 kernel 的实现里 | 写在算子契约层：固定硬件、形状集合、阈值、自动执行 | [《算子库的分层与归属》](/operator-library-layering-and-ownership.html) |
| 硬件亲和度高就该放进厂商库 | 状态耦合优先：custom all-reduce 留在引擎 | [《算子的放置判据》](/operator-placement-criteria.html) |
| 同一请求成批跑输出变了，是 bug | 默认只承诺容忍度级；开了批不变仍不同才是 bug | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 两边都开批不变，训推就一致 | 两边的 kernel 不同，规约顺序本来就不同 | [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html) |
| 新 GPU 没有 MoE 调优文件会报错 | 只打一条警告，用默认配置，结果正确、可能更慢 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| CI 能拦住性能退化 | vLLM 的基准都要手动运行，比较脚本不以失败退出；要拦，得自己立一道性能门禁 | [《调优配置与性能回归》](/tuning-configs-and-performance-regression.html) |
| vLLM 与 SGLang 可以装在同一个环境里 | 两边对 FlashInfer 各写一个 `==`，pip 无解 | [《依赖、构建与交付》](/dependencies-build-and-delivery.html) |
| 没人调用的 kernel 可以放着不管 | 测试、基准、`CMakeLists.txt` 让它一直被编译和测试 | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) |
| 更快就可以成为默认 | FlashInfer 采样第一次只凭「更快」进默认，不到一年因非法内存访问撤回；还要异常输入的检查、两种设置都跑的测试和退回开关 | [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) |
| 库里有了，算子就下沉了 | 要引擎删掉自己的那份，维护负担才转移 | [《算子在库之间的流动》](/operators-flowing-between-libraries.html) |
| 新卡缺算子就退 CPU，能跑就行 | 每层都调的算子退 CPU，一步慢到秒级 | [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html) |
| 各套选择机制写法不同，统一成一套就好了 | 做决定的时间点由实现绑了什么决定，一套机制管不了三种时间点；没有理由的只是登记、能力声明、覆盖入口、日志的写法 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |
| vLLM IR 被弃用，证明做决定的时间点不该统一 | IR 只统一了什么都不绑的那一类，没有尝试统一时间点；依据是绑的东西对时间点的硬约束 | [《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html) |

Table: 常见误区与事实

## 五、通关自测

### A. 判断与计算（10 题）

1. 计算：H100 上 decode batch 为 64，`down_proj`（K = 14336，N = 4096，bf16）的算术强度是多少？8192 个 token 的 prefill 呢？各在拐点哪一侧？

   <details markdown="1"><summary>答案</summary>

   decode：$$1 / (\frac{1}{64} + \frac{1}{14336} + \frac{1}{4096}) = 62.7$$ FLOP/B；prefill：$$1 / (\frac{1}{8192} + \frac{1}{14336} + \frac{1}{4096}) = 2294$$ FLOP/B。拐点约 295：decode 在下面（带宽受限），prefill 在上面（算力受限）。

   </details>

2. 计算：Llama 3 8B、seq 8192、bf16、Megatron-LM，SwiGLU 一层为反向保存多少？打开 `fp8_input_store` 后 32 层一共省多少？torchtitan 的逐元素写法不开重计算呢？

   <details markdown="1"><summary>答案</summary>

   `TritonSwiGLUFunction` 存 [8192, 28672] bf16：8192 × 28672 × 2 字节 = 448 MiB；FP8 保存 224 MiB 一层，32 层从 14 GiB 降到 7 GiB，省 7 GiB。逐算子执行存三个 [8192, 14336] bf16，672 MiB 一层、32 层 21 GiB；编译这一段后 448 MiB、14 GiB。

   </details>

3. 计算：一个请求的 `block_table` 行是 [11, 6, 20]，block_size 16，本步写位置 37。`slot_mapping` 里是多少？

   <details markdown="1"><summary>答案</summary>

   37 // 16 = 2，取块号 20；37 % 16 = 5；slot = 块号 × 16 + 块内偏移 = 20 × 16 + 5 = 325，写到块 20 的第 5 格。逐个 token 的算法在《算子开发》的[《attention 后端与 KV cache（上）》](/attention-backends-layout-write-and-read.html#4-blockblock_sizeblock_tableslot_mapping)里。

   </details>

4. 判断：两卡张量并行、`--enforce-eager`，一个正好 1024 个 token 的 batch 的 all-reduce 走 custom all-reduce。

   <details markdown="1"><summary>答案</summary>

   错。消息 1024 × 4096 × 2 B = 8 MiB，H100 两卡时 FlashInfer 单独 all-reduce 的上限是 64 MiB，由它接，轮不到 custom all-reduce。换成四卡也不走 custom：FlashInfer 上限是 2 MiB，`should_custom_ar` 又要求严格小于 8 MiB，所以由对称内存接（上限 32 MiB），多播不可用时走 NCCL。

   </details>

5. 判断：vLLM v0.35.0 默认配置下，一个请求单独跑和混在 64 个请求里跑，贪心解码的输出不同，说明有 bug。

   <details markdown="1"><summary>答案</summary>

   错。默认只承诺容忍度级：`rms_norm` 按 token 数把线程上限定为 1024 或 256（hidden 4096、bf16 时实际是 512 或 256 个线程），Triton attention 在请求少、每个请求的 query 都很短（例如全是 decode）时把 KV 切 16 段，cuBLAS 按形状选 split-K；规约顺序不同、末位不同，logit 接近时 argmax 翻转。vLLM 的测试要求默认模式下出现这种差异。差得超出容忍度，或者开了 `VLLM_BATCH_INVARIANT=1` 仍不同，才是 bug。

   </details>

6. 计算：Mixtral-8x7B 用 TP=4 跑在 H100 SXM 上、bf16。vLLM 找哪个调优文件？一次调用 40 个 token 时用哪个键？

   <details markdown="1"><summary>答案</summary>

   `E=8,N=3584,device_name=NVIDIA_H100_80GB_HBM3.json`：中间维度 14336 / 4 = 3584，bf16 不写 `dtype`。M = 40 离 32 和 48 都是 8，取先遇到的 32。

   </details>

7. 计算：vLLM v0.33.0 第一次默认装上 NCCL 2.30.7，那时它已经发布多少天？分别卡在哪两次钉版本上？

   <details markdown="1"><summary>答案</summary>

   149 天：NCCL 2.30.7（2026-06-04）→ PyTorch 2.14.0 的 CUDA 13.0 wheel 用 `nvidia-nccl-cu13==2.30.7` 钉住（08-27，隔 84 天）→ vLLM v0.33.0 用 `torch==2.14.0` 钉住（10-31，再隔 65 天）。

   </details>

8. 判断：CUDA PagedAttention 的最后一个包内调用者在 2025-11-28 消失，从那天起这个 kernel 就不再被编译和测试。

   <details markdown="1"><summary>答案</summary>

   错。`CMakeLists.txt`、测试和基准里还引用着它，它一直被编译和测试到 2026-07-02 删除（随 v0.25.0 发布），中间隔了七个月。测试和基准也是调用者，删除要沿准入链倒着拆。

   </details>

9. 计算：融合 all-reduce + RMSNorm 在 2025-07-11 接进 vLLM，2026-02-11 在 `-O2` 下默认打开。从接入到默认隔了多少天？默认打开后出错时由谁止血？

   <details markdown="1"><summary>答案</summary>

   215 天。2026-02-15 发现 DeepSeek V3 NVFP4 上出错，vLLM 对未显式设置的用户关掉默认，02-20 把 FlashInfer 从 0.6.3 升到 0.6.4 后重新打开。库修 kernel 并发版，引擎负责发现、关默认、改钉版本、再打开，前提是引擎留着不融合的路径。

   </details>

10. 判断：一块经 `vllm.platform_plugins` 接入的新卡没有提供 attention 后端，vLLM 会退到参考实现，只是慢一些。

    <details markdown="1"><summary>答案</summary>

    错。`CustomOp` 不覆盖时走参考实现；attention 没有参考实现，插件不覆盖 `get_attn_backend_cls` 就直接报错，低比特线性层不覆盖也报错。

    </details>

### B. 跨篇综合（5 题）

1. vLLM v0.35.0、两块 H100、Llama 3 8B，`post_attention_layernorm` 这次 RMSNorm 在 TP=2 默认、TP=1 默认、TP=2 `--enforce-eager` 三种配置下各由哪一层的什么执行？部署者开着编译、又显式让 `rms_norm` 用 vLLM 自己的 kernel，模型是按张量静态量化的 FP8，又会怎样？

   <details markdown="1"><summary>答案</summary>

   [《算子库的分层与归属》](/operator-library-layering-and-ownership.html)：TP=2 编译时，若 `AllReduceFusionPass` 启用且编译区间上界不超过融合上限，匹配的 all-reduce、加残差和 RMSNorm 一起换成 FlashInfer 的 `allreduce_fusion`（领域库）；否则 RMSNorm 由 Inductor 生成；TP=1 没有 all-reduce，RMSNorm 由 Inductor 生成（框架与编译器）；`--enforce-eager` 不编译，调 vLLM 自己的 `_C.fused_add_rms_norm`（引擎专属）。《算子开发》的[《算子的实现路线》](/operator-implementation-routes.html)与本系列的[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)：`rms_norm` 首选的不是参考实现，`enable_norm_fusion` 为真，`RMSNormQuantFusionPass` 运行，「`fused_add_rms_norm` 后接静态 FP8 量化」被换成 `fused_add_rms_norm_static_fp8_quant`；这正是它还不能删的那类配置。若模型的 `rms_norm_eps` 不是模式里注册的 1e-5、1e-6，匹配不上，退成两个 kernel、11 B / 元素，比默认还差。

   </details>

2. 同一套部署从 H100 换到 compute capability 10.0 的 Blackwell：attention 后端、W4A16 线性层、`rms_norm` 的 `oink` 实现、MoE 调优文件、wheel 里的机器码，各会怎样？

   <details markdown="1"><summary>答案</summary>

   attention：Blackwell 上候选表优先 `FLASHINFER`，Hopper 优先 `FLASH_ATTN`（[《推理侧算子》](/inference-side-operators.html)）。W4A16：Machete 要求算力正好 90，选中 Marlin（《算子开发》的[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)）。`oink`：要求 compute capability ≥ 10.0，`supported` 为真，但只有设了 `VLLM_USE_OINK_OPS=1` 才进表，默认表不变（《算子开发》的[《算子的运行与排障》](/operator-runtime-and-troubleshooting.html)）。MoE：没有这块卡的文件就打一条警告、用 `get_default_config`，要在这块卡上跑 `benchmark_moe.py --tune`（[《调优配置与性能回归》](/tuning-configs-and-performance-regression.html)）。机器码：x86_64 发布列表含 10.0，通用 kernel 有机器码；只编了 `9.0a` 的 kernel（如 Machete）在这块卡上没有可用的机器码，真被调用就报 no kernel image（[《依赖、构建与交付》](/dependencies-build-and-delivery.html)）。

   </details>

3. RL 团队报告：rollout 用 vLLM、训练用 torchtitan，同一份 bf16 权重算出的 logprob 每 token 差约 1e-4 到 1e-3。按哪几篇的结论排查、判断要不要修？要做到逐位相同付出什么？

   <details markdown="1"><summary>答案</summary>

   [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)：先固定 batch 组成或两边都开批不变，排除随 batch 变的差异；确认精度格式相同（不是 FP8 对 bf16）；剩下是实现不同，各自和 fp32 参考比，都在容忍度内就是规约顺序的噪声，这个量级在 dense 模型上属于这一类，RL 可以用重算或截断的重要性采样处理。[《训练算子与推理算子的对比》](/training-vs-inference-operators.html)：差异的来源是实现分离，例如同一个 RMSNorm，PyTorch 的 kernel 舍入一次、vLLM 的参考实现舍入两次；logprob 一边是 `-F.cross_entropy`、一边是 `_topk_log_softmax_kernel`。逐位相同要两边逐算子用同一个 kernel 且都批不变（TitanRL：统一模型定义、共用批不变 GEMM 与 softmax、`num_splits=1`、相同 NCCL 设置、并行度相同），代价是计算慢 2.4 到 2.9 倍。

   </details>

4. 下面四个差异，按[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)的分法各是必然的还是偶然的？（a）低比特线性层的候选全被拒时在加载阶段报错，all-reduce 的候选都不接时落到 NCCL；（b）all-reduce 把能力检查拆成启动时的 `disabled` 和每次调用的 `should_*`，MoE 的专家实现把全部检查写在一个 `is_supported_config` 里；（c）attention 用 `--attention-backend` 只能指定一个后端，vLLM IR 用 `--ir-op-priority` 能写完整顺序；（d）线性层选择成功时丢弃拒绝理由，attention 在 debug 日志里列出每个被拒后端的理由。

   <details markdown="1"><summary>答案</summary>

   （a）必然。[《推理侧算子》](/inference-side-operators.html)：低比特权重在加载后被重排成选中 kernel 自己的布局，属于绑持久布局；一个什么都能做的兜底意味着解量化再乘，`qkv_proj` 一次 decode 调用的权重访存下限约为原生 kernel 的 8.8 倍，所以没有兜底、选不到就报错。all-reduce 按每次调用的消息大小选，绑的是本步属性，各实现读写同一个普通张量，退到 NCCL 不用改任何状态。（b）必然。每次调用才定的选择点，检查在热路径上，所以拆成两半；构造时只选一次的没有这个压力。（c）偶然。覆盖入口能做到什么程度（写完整顺序、指定一个、过滤、删候选）是各处各写各的，和绑什么无关。（d）偶然。两者都是构造时选一次，时间点相同，做法不同。

   </details>

5. 一家树外硬件插件要给 vLLM 接两样东西：自己的低比特线性层 kernel，和自己的融合采样。按[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)和[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)的事实，各从哪里进、有什么限制？按后一篇的主张应当怎样写，这条主张自己列了哪些代价？

   <details markdown="1"><summary>答案</summary>

   事实：线性层用 `register_linear_kernel` 登记，九张候选表里能进八张（[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)），而且只能追加到表尾，排不到树内候选前面。采样没有树外入口，要改树内的四处（[《一个理想的算子选择层》](/an-ideal-operator-selection-layer.html)）。主张四：两件事都是「往某个选择点加候选」，应当是同一个登记函数，参数是选择点的名字、候选和它相对已有候选的位置，候选自带能力声明，登记后和树内候选走同一个循环，自动得到选择记录和契约测试。这是主张，v0.35.0 里没有。它自己列的代价：扩展点是对外的承诺，收成三种后每一种的签名更难改；让插件指定位置，两个插件都要排第一时要有规则；现有插件要迁移（vllm-gaudi 一家就有 26 处 `register_oot`），顺序得是先有替代、再给弃用期、最后删除，和[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)讲的弃用三段是同一类流程。

   </details>

跨库迁移与设备回退在 [RMSNorm 通关任务](#rmsnorm-capstone) 中验收。

### C. 面试题（7 题）

1. 训练和推理的算子是不是分开的？有什么区别？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 契约统一、实现分离：schema、数学语义、PyTorch 原语写的参考实现、容忍度与测试共用一套；kernel 按负载分组，只有 cuBLAS 的 GEMM、NCCL 这类与负载无关的下层真正共用。(2) 分叉的根源两个：要不要反向（契约形式、保存什么、融合、验收），M 多大、变不变（`gate_up` 训练 2493、decode 62.9，拐点 295）；prefill 的 M 和训练一样、签名和 decode 一样，说明这是两个根源；KV cache、采样、库来源由这两条推不出。(3) 具体对照：同一个 SwiGLU，Megatron 返回新张量、存 448 MiB，vLLM 预分配输出、什么都不存；CUDA Graph 两边都用，训练一次更新录一张、形状不许变，推理按 51 个大小录多张；确定性在训练是跑两次相同，在推理是批不变。(4) 状态的时间尺度：训练以步和迭代为单位进 checkpoint，推理以请求为单位跨步、不进 checkpoint。(5) 代价：实现分离带来数值差，用容忍度与一致性模式管理。
   **追问方向**：契约也分两套行不行；RL 的训推 logprob 差怎么处理；prefill 和训练前向能不能共用 kernel。
   **好答案与一般答案的区别**：一般答案说「训练要反向、推理不要」；好答案把「要不要反向」和「M 多大、变不变」分开，用 prefill 作证，给出算术强度的数字说明瓶颈相反，并说清共享边界在契约层、为什么契约不能分两套。

   </details>

2. 算子库分几层管理？各层由谁维护、怎样协作？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 四层按作用范围：硬件厂商库、独立领域库、框架与编译器、引擎专属；依赖只指向作用范围更大的层。(2) 工具链（CUTLASS、Triton、CuTe DSL）与分层正交，层由谁维护定义决定。(3) 发版节奏从约 14 周到约 1.5 周，下层版本到引擎是沿途钉版本延迟之和（NCCL 149 天）。(4) 层间契约四种：精确 wheel 版本、版本范围加运行时探测（142 处 `is_te_min_version`）、C ABI、算子 schema 与 Python API；契约越松越要测试补。(5) 归属按调用点和配置说：同一个 RMSNorm 落在三层。(6) 团队契约签在算子契约层：参考实现、容忍度、形状集合、硬件、基线与阈值，自动验收。
   **追问方向**：领域库怎样声明对 NCCL 的版本要求；`bench_ir_ops.py` 为什么还不算承诺；新模型先用什么实现。
   **好答案与一般答案的区别**：一般答案按技术栈分层（CUDA / Triton / Python）；好答案按接口由谁定义、给多大范围用来分，并能说出层间契约的形式和版本传递的延迟。

   </details>

3. 你的团队写了一个比现有实现快 30% 的融合 kernel，放进 vLLM、FlashInfer，还是硬件厂商的库？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先查状态耦合：把 schema 的每个参数追到产出它的地方，带引擎私有格式（KV 布局、`slot_mapping` 的 -1、进程组与 CUDA Graph 地址登记、每请求随机数）且拆不开的留在 vLLM。(2) 能拆先拆：读状态的 kernel 由库定义显式接口、引擎写翻译层；状态在初始化时传一次。(3) 无状态后依次看算法收敛（契约还在变先在引擎里迭代）、能否交给编译器（RMSNorm）、跨框架复用（多个引擎要 → FlashInfer 这类领域库）、行业标准原语（→ 厂商库）。(4) 发版与维护：FlashInfer 约 1.5 周一版、引擎钉版本；放下去要库团队能承担回归、引擎保留回退。(5) 代价不对称：放太高是复制，可以事后下沉；有状态的放太低很难收回。(6) 例子：KV 写入留引擎，FP8 块量化 GEMM 交 DeepGEMM，融合 all-reduce 交 FlashInfer。
   **追问方向**：custom all-reduce 硬件亲和度很高为什么留在引擎；采样 kernel 交出去后带 seed 的请求怎么办；下沉后出了回归谁止血。
   **好答案与一般答案的区别**：一般答案按「通用就往下放」；好答案先查参数来源，说出状态耦合优先的理由和能拆先拆的两种拆法，并给出放错层的不对称代价。

   </details>

4. 推理结果和训练结果对不上，是 bug 还是可以接受的误差？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 根源是浮点加法不满足结合律，规约在 GEMM 的 K、RMSNorm 的平方和、attention 的 KV、all-reduce 里都有。(2) 三种来源依次排除：同实现随 batch 组成（开批不变看是否消失）、精度格式（FP8 的误差有方向，用分布级指标）、不同实现（各自和高精度参考比，超容忍度的一边有 bug，逐层导出找第一个出差的算子）。(3) dense 模型上规约顺序带来的 logprob 差 1e-4 到 1e-3，可由算法侧处理。(4) 一致性四级与代价：逐位相同慢 2.4 到 2.9 倍；框架默认只承诺容忍度级。(5) 谁签字：要哪一级由结果的使用者决定，每一级落成一个会失败的检查。(6) 批不变模式在 Hopper 与 Ampere 上的不同做法，以及线性层为什么两边都换。
   **追问方向**：批不变和确定性的区别；FP8 量化模型怎样验收；Hopper 上关了 split-K 为什么还不够。
   **好答案与一般答案的区别**：一般答案说「浮点误差，正常」；好答案给出判别顺序、各级一致性的代价和签字方，并区分有方向的格式误差与无方向的顺序噪声。

   </details>

5. 外部 kernel 库引进来之后，版本和性能回归由谁负责？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 三种接入方式决定责任：按 commit 构建时构建、体积、ABI 归引擎；pip 钉版本时跟上游节奏、一个环境一个版本；运行时接入时兼容性交给部署者。(2) 升级一个 pip 依赖要改钉版本、重建镜像、跑全量测试、核对性能；能力探测会把接口不兼容变成静默的性能回归。(3) 两个引擎钉不同版本，各自升级、各自回滚，JIT 缓存各编各的。(4) 回归体系：kernel 层与引擎层基准都要手动跑；调优配置里没有 kernel 版本，kernel 改了旧配置照样加载；要自动拦，得给主力用例立一道门禁，基线进仓库、按机型分开、换基线有人签字。(5) 下沉后的分工：库修 kernel 并发版，引擎负责发现、按条件关默认、改钉版本、再打开，前提是保留不融合 / 不替换的路径。(6) 拿回的四种程度：钉上游、维护分支、打补丁、移植。
   **追问方向**：vLLM 为什么把 DeepGEMM 从钉上游改成维护分支；FlashInfer 升级要改哪几处；怎样让调优配置的过期可见。
   **好答案与一般答案的区别**：一般答案说「谁引入谁负责」；好答案按接入方式划责任，说出回归在哪里会静默发生，以及引擎保留回退路径的意义。

   </details>

6. 新硬件进来，适配工作落在哪一层？框架怎样同时兼容几种硬件生态？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 插件四类：设备扩展（`PrivateUse1`、12 个最小算子、CPU 回退、进程组后端）、平台类（`vllm.platform_plugins`）、算子实现与默认选择（`register_oot`、`custom_ops` 的默认值、attention 后端、`register_linear_kernel`）、覆盖矩阵与回退。(2) 不碰：契约与参考实现、模型代码、调度器与 KV cache、其他平台的平台类。(3) 生态形态不同：CUDA 第三方填满领域库，ROCm 由 AITER 提供，XPU 引擎 kernel 在外部包，TPU 连平台类都在外部。(4) 兼容靠一份契约、开放的登记簿、平台给的默认选择，按能力查询不按名字判断。(5) 回退代价：参考 / 模拟 / 组合是倍数级，CPU 回退是数量级；attention 没有参考实现。(6) 成本是乘出来的：9 格式 × 4 平台 110 个条目，插件在主仓库只有一个 soft fail 步骤。
   **追问方向**：登记了 `RMSNorm` 的子类却没走到自己的 kernel，先查什么；两个插件同时激活会怎样；插件平台怎样拿到低比特 kernel。
   **好答案与一般答案的区别**：一般答案说「实现一个后端」；好答案按层列出插件的四类工作与禁区，并说明哪些缺口能静默回退、哪些必须报错。

   </details>

7. 让你从零设计一个推理引擎的算子选择层，你会统一什么、分开什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先分清事实和主张：下面 (2) 是能在 vLLM 源码里核对的约束，(3) 到 (5) 是设计意见，没有实现和测量。(2) 做决定的时间点不能统一：绑持久布局的在构造或加载时选一次，绑本步属性的每次调用选，绑图的形状的在编译时选，什么都不绑的任选；同时绑两样的（MoE 层）拆成两个选择点。(3) 该统一的是时间点之外的三样：每个算子一份契约（参考语义、判定方式、测试入口），登记的实现自动进入比对；选择时声明能力、记录结果、接受覆盖的接口形状；树外硬件加候选的入口。(4) 头部模型可以在模型代码里直接调用融合 kernel、绕开选择点，但和长尾模型共用 kernel 与契约测试。(5) 约束来自 vLLM IR 的教训：不改变调用路径，不引入新的中间表示和 pass。(6) 主动说出弱点：公共的选择循环容易长成新的一层；头部模型的契约没有执行机制；上游半年来在减少跨算子的公共抽象、只在 MoE 和线性层内部抽公共代码，所以只能在现有机制被修改时顺手对齐，第一步例如把线性层选择循环里已经攒下的拒绝理由返回出来。
   **追问方向**：vLLM IR 在四个条件上得分最高，为什么还被弃用；低比特线性层为什么不能加一个参考实现作兜底；每步才定的选择怎样观测，开了 CUDA Graph 又怎样。
   **好答案与一般答案的区别**：一般答案说「做一个统一的注册表加优先级」；好答案先指出哪些差异是硬约束、统一不了，再说该统一的是契约和接口形状而不是调用入口，并且把自己的方案标成主张、讲出它最可能失败的地方。

   </details>

### D. 通关任务：把 RMSNorm 交给两个消费方 {#rmsnorm-capstone}

算子库提供一个新实现，两个推理引擎分别接入。初始状态都走旧实现；给新实现补齐验收后才改默认。用无权重 RMSNorm 代替真实的融合 all-reduce + RMSNorm：这里不做集合通信、不接真引擎、不实现反向。CPU 只验注册、选路、兼容与门禁机制；GPU 性能要在目标卡上另测。生态案例以推理为主，不用这次结果推断训练支持。

#### 契约、两个实现与故障注入 {#rmsnorm-contract}

输入是 CPU 上有限的 float32，推理前向，最后一维非空；此练习的数值样本取零、常规幅值和非连续布局。逐行计算 `x / sqrt(mean(x²) + 1e-5)`，返回同形状、同 dtype 的连续新张量，不修改输入。下文把登记在同一份契约下的一个实现叫 provider。旧 provider 用显式公式和 float64 中间值，新 provider 用 ATen 的 RMSNorm；两个注册入口共用一个 Fake 定义。参考值不调用候选实现。验收容忍度是 `atol=2e-6, rtol=1e-5`，不是低精度或任意幅值的承诺。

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
| 读过 | 能说出各篇各讲什么；知道参考实现、容忍度、四层、六条判据、批不变、调优配置、下沉、`PrivateUse1`、选择协议这些名词 |
| 掌握 | A 组能不翻书答对 8 题以上<br/>B 组能解释每题的取舍<br/>RMSNorm 通关任务的四份产物都能由其他人复验 |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释各篇里反直觉的结论（硬件亲和度高的算子留在引擎、默认模式要求成批输出不同、kernel 改了旧配置照样加载、库里有了不算下沉）为什么成立<br/>能说出每个机制的代价：字节、毫秒、天数、人<br/>能把《一个理想的算子选择层》里的事实和主张分开讲，并说出主张的弱点 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组 5 题、C 组每题能说出一半以上要点，且 RMSNorm 通关任务的四份产物全部通过验收。

## 六、下一步

本系列讨论的是 AI-Infra 引擎层在「算子」这个横截面上的组织与治理：一步推理与一步训练的算子来自哪里、放在哪一层、归谁、怎样保持正确、快、能交付，以及算子在库之间、在硬件生态之间怎样流动。以下方向与它紧邻，但不在范围内：

- **单个算子怎样实现、怎样接进引擎**：契约与交付、实现路线与融合办法、每类算子的实现与接入、多个实现的选择与回退、运行与排障，在[《算子开发：从一个 kernel 到接进训练与推理引擎》](/operator-development-from-kernel-to-engine.html)。本系列把它当作前置，直接用它的词汇，只讲这些算子多到几百个之后怎样组织。
- **怎样写一个快的 kernel**：CUDA 执行模型、Roofline、访存与 Tensor Core、FlashAttention 的算法，在[《GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention》](/gpu-kernel-engineering.html)。本系列只用算术强度判断瓶颈在哪一侧，不讲 kernel 内部怎样写。
- **算子系统本身的机制**：schema、DispatchKey、`torch.library`、C++ 扩展与 `torch.compile` 的三段，在[《PyTorch 深度实践：从 Tensor 到深度学习运行时》](/deep-dive-into-pytorch.html)。本系列把这些机制当作已知，只讲算子在它们之上怎样分层、归属和交付。
- **ML 编译器的内部**：Inductor 怎样调度与融合、Triton 编译器的 pass 与 layout。本系列把 Inductor 当作四层里的一层算子来源，只看由它生成的算子归哪一层。
- **推理引擎的其他部分**：调度、KV cache 管理、Platform 与 Attention Backend 的抽象，在[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。本系列只看这些部分对算子提出的要求（`slot_mapping`、`block_table`、CUDA Graph 捕获）。
- **训练的并行策略与显存账**：TP / PP / FSDP、重计算的策略选择、checkpoint 格式，在[《大规模训练工程：从并行策略到容错恢复》](/large-scale-training-from-parallelism-to-fault-tolerance.html)。本系列只讲重计算与卸载对算子的要求。
- **集合通信的内部**：NCCL 的算法与通道、RDMA，在[《通信与互联：从 NCCL 到 RDMA》](/communication-and-interconnect-for-ai-infra.html)。本系列只讲 all-reduce 的几种实现怎样按消息大小选、怎样和 RMSNorm 融合。
- **量化算法本身**：GPTQ 的误差模型、FP8 与 FP4 格式的精度取舍，在[《高效推理与压缩（算法侧）：解码、投机、量化与 KV》](/efficient-inference-and-compression-for-llms.html)。本系列只讲低比特格式作为算子契约的一部分：权重布局属于 kernel，候选表按格式和平台分开登记。
- **训推不一致的算法侧处理**：重要性采样修正、off-policy 的容忍程度，在[《RL 后训练基础设施：rollout 与训练如何共享一组 GPU》](/rl-post-training-infrastructure.html)。本系列只回答差落在哪些算子上、怎样判别与消除。
- 本系列在整张地图上的位置（计算栈的「框架与算子库」）见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)；三张地图如何拼在一起见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《算子工程：从一个 kernel 到算子库生态》](/operator-engineering-from-kernel-to-library-ecosystem.html)。

[^q0]: 十二个，即总纲「最终目标」表里的十二个问题：推理一步每个算子来自哪个库（五处来源、五类契约）；训练一步每个算子来自哪个库（PyTorch 原生为主线、反向与保存、重计算、优化器，换成 Megatron-LM + TE 变了哪几行）；训练和推理的算子是不是分开的（契约统一、实现分离，两个根源）；算子库分几层、各层归谁（四层、发版节奏、层间契约、承诺签在契约层）；新算子放哪一层（六条判据、状态耦合优先）；结果对不上是不是 bug（三种不一致、四级一致性）；线上是不是最快、会不会悄悄变慢（调优配置的生命周期、四种选择策略、回归体系、性能门禁）；外部算子库怎样引入和升级（三种接入方式、JIT 与 AOT、和 Python / libtorch / CUDA 对齐）；新算子怎样进入稳定集合、什么时候删（五个状态、关口、进默认的证据、倒着拆）；什么时候下沉、什么时候拿回（三步、四种程度）；新硬件怎样接入、几种生态怎样同时兼容（插件四类、一份契约加登记簿加平台默认）；从零设计一个算子层该统一什么、该分开什么（必然的与偶然的两类差异；主张时间点不统一，契约、选择协议、树外登记三项统一；改造的例子与落地第一步）。详见[第二章](#二逐篇回顾)。
[^q1]: 算术强度 $$1 / (\frac{1}{M} + \frac{1}{K} + \frac{1}{N})$$、H100 拐点 295：decode batch 64 的 `down_proj` 62.7、`gate_up` 62.9，prefill 2294，训练 `gate_up` 2493；SwiGLU 一层 672 / 448 / 224 MiB；重计算四档 1088 / 736 / 288 / 64 MiB；`rstd` 32 KiB；fused AdamW 28 B 对 foreach 80 B；2585 个 schema、209 条 `backward`、688 条求导规则、`core` 193 个条目；发版间隔 14 / 8 / 4 / 2 / 1.5 周（NCCL、PyTorch、TE、引擎、FlashInfer），NCCL 到 vLLM 149 天；bf16 rtol 1.6e-2、`rms_norm` 的 float16 atol 1e-2，逐位相同慢 2.4 到 2.9 倍；369 个 MoE 调优文件、18 × 1920 次测量、94 个带 `triton_version`、9 个拼不出；8 个外部项目（7 + 1），vLLM 钉 FlashInfer 0.7.6.post1、SGLang 钉 0.7.7；融合 all-reduce + RMSNorm 215 天；`PrivateUse1` 12 个最小算子，低比特 110 个条目，CPU 回退每步约 1.1 s；绑的东西四类、能力声明五种形式、树外入口十三个、20 个模型 37 个厂商子目录。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 判断、跨篇分析和面试题只能验收能否说清；[RMSNorm 通关任务](#rmsnorm-capstone)还要交付可复验的代码、覆盖与性能记录、共享契约与支持矩阵、迁移与回滚记录。两部分都过才算掌握。详见[通关自测](#五通关自测)。
