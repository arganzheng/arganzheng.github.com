---
layout: post
series: operator-engineering
title: "算子工程（12）：一个理想的算子选择层——该统一什么、该分开什么"
subtitle: "An Ideal Operator Selection Layer: What to Unify and What to Keep Apart"
tags: [Operator, Kernel, vLLM, Architecture, AI-Infra]
catalog: true
updated: 2026-12-25
---

> **更新 @2026-12-25**：本文讨论的现状以 vLLM v0.35.0（2026-12-08 发布，晚于本文日期）为准，事实取自《算子开发》系列各篇。

[《算子开发》](/operator-development-from-kernel-to-engine.html)系列一类一类地讲了算子怎样实现、怎样接进 vLLM，每一类都带着自己的一套「这一次用哪个实现」的办法。[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)按什么时候定把它们分进三张表，共十七行，从比较里得出评判一个选择层的四个条件，并且说明那一章给的是评判条件，「不是一套架构设计」。本系列的[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html)又从新硬件接入的角度，归纳了让硬件差异留在插件里的五条设计。

这一篇往下走一步：照这些条件，如果从零组织一个覆盖全部算子的算子层，哪些东西该做成一套，哪些该分开。

**本文是设计讨论，不是源码分析。**文中有两种句子，读的时候要分开：

1. **事实**：vLLM v0.35.0 的源码、上游的 [RFC](# "tip: Request for Comments，开源项目里征求意见的设计提案。vLLM 的 RFC 以 GitHub issue 的形式发布。") 和 PR 里能核对的内容。每一条都带出处：指向《算子开发》对应小节的链接，或者上游的 issue、PR；
2. **主张**：本文作者的设计意见。写在标着「主张」的提示块里，或者用「应当」「建议」这类措辞。主张描述的东西 vLLM 里没有，也没有人实现和测量过。

贯穿的例子沿用[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#二一次选择)的那一个：[H100](# "tip: NVIDIA Hopper 架构的数据中心 GPU，compute capability 为 9.0。") 上服务 Llama 3 8B 的 [GPTQ](# "tip: 一种训练后量化方法：逐层求解，把权重量化到 4 bit 或 8 bit。") 4 bit 量化版本（权重 4 bit、激活 16 bit，写作 W4A16），每层的 `qkv_proj` 要从 CUDA 的七个候选里选一个矩阵乘 kernel。本文的核心问题是：

> **vLLM v0.35.0 里选实现的机制有十来套，它们之间的差异，哪些是算子本身决定的，哪些只是各写各的？[^q0] 从零设计一个覆盖全部算子的算子层，该统一什么、该分开什么？[^q1]**

> **做决定的时间点由实现绑了什么决定，不该统一；该统一的是时间点之外的三样东西：每个算子的契约，选择时声明能力、记录结果、接受覆盖的接口形状，以及树外硬件登记实现的入口。头部模型可以绕开选择点直接调用 kernel，但不该绕开契约。**

## 一、总览

本文按**从现状到主张、再到主张的弱点**来组织：第二章把现状里的差异拆成必然的和偶然的两类；第三章讲不该统一的那一样，做决定的时间点，以及 vLLM IR 这次统一尝试留下的教训；第四、五、六章各讲一样该统一的底座；第七章讲模型定义分成两轨之后，底座怎样被两轨共用；第八章把主张画成一张图、列成一张对照表；第九章写这套主张站不住的地方。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从现状里的两类差异，到一样不统一、三样统一的主张，再到主张的弱点
flowchart TB
    subgraph GF["现状（第二章）"]
        direction TB
        C2["<b>必然的差异与偶然的差异（第二章）</b><br/>• 必然的：绑的东西不同，能做决定的时间点就不同<br/>• 偶然的：登记、能力声明、覆盖入口、日志各写各的<br/>• 同一类事并存的几套壳"]
    end
    subgraph GC["主张（第三～七章）"]
        direction TB
        C3["<b>不统一做决定的时间点（第三章）</b><br/>• 一套机制管不了三种时间点<br/>• vLLM IR 统一了不绑的那一类，仍被弃用<br/>• 选择点的个数由绑的东西决定"]
        C456["<b>统一三样底座（第四～六章）</b><br/>• 契约（第四章）<br/>◦ 参考语义、容忍度、自动比对<br/>• 选择协议（第五章）<br/>◦ 能力声明、选择记录、覆盖入口的形状<br/>• 树外登记（第六章）<br/>◦ 插件面对少数几个形状一致的扩展点"]
        C7["<b>头部模型与长尾模型分轨（第七章）</b><br/>• 头部模型按硬件各写一份，直接调用融合算子<br/>• 长尾模型走共用的定义和选择点<br/>• 两轨共用 kernel 与契约测试"]
        C3 -- "时间点之外，还有什么可以是一套" --> C456
        C456 -- "模型定义分开以后，底座谁在用" --> C7
    end
    subgraph GR["汇总与反驳（第八、九章）"]
        direction TB
        C8["<b>总图与逐项对照（第八章）</b><br/>• 三层的总图<br/>• 现状与主张的逐项对照表"]
        C9["<b>这套主张站不住的地方（第九章）</b><br/>• 协议本身是一层新抽象<br/>• 头部模型的契约测试由谁保证<br/>• 迁移成本与上游的实际选择"]
        C8 -- "逐条找弱点" --> C9
    end
    C2 -- "只有偶然的那一类值得统一" --> C3
    C7 -- "把各条主张放进一张图" --> C8
    classDef fact fill:#e3f2fd,stroke:#1565c0
    classDef claim fill:#fff3e0,stroke:#b45309
    classDef review fill:#e8f5e9,stroke:#2e7d32
    class C2 fact
    class C3,C456,C7 claim
    class C8,C9 review
```

**说明**：

- **现状：必然的差异与偶然的差异**：十九项选择机制里，时间点的差异和它带来的几项后果是算子绑的东西决定的；登记方式、能力声明的形式、覆盖入口、日志级别的差异没有这样的理由（[第二章](#二现状里的差异必然的与偶然的)）。
- **主张 ① 不统一做决定的时间点**：v0.35.0 里把一类算子统一成一层的尝试是 vLLM IR，它的收益、代价和上游弃用它的理由；由此得到的主张是选择点的个数跟着绑的东西走（[第三章](#三不该统一的做决定的时间点)）。
- **主张 ② 统一三样底座**：
  - 契约：每个算子一份参考语义和容忍度，登记的实现自动进入比对（[第四章](#四该统一的底座之一契约)）；
  - 选择协议：各个选择点在各自的时间点选，但声明能力、记录结果、接受覆盖用同一种接口形状（[第五章](#五该统一的底座之二选择协议)）；
  - 树外登记：硬件插件面对的扩展点收成少数几种形状（[第六章](#六该统一的底座之三树外登记)）。
- **主张 ③ 头部模型与长尾模型分轨**：上游两份 RFC 定下的方向，以及分轨之后哪些东西仍应当共用（[第七章](#七头部模型与长尾模型分轨)）。
- **汇总**：一张三层的总图和一张现状与主张的对照表（[第八章](#八总图与逐项对照)）。
- **反驳**：反对意见、没有解决的问题，以及上游的实际选择说明了什么（[第九章](#九这套主张站不住的地方)）。

| 章 | 主题 | 内容 | 性质 |
|---|---|---|---|
| 二 | 必然的差异与偶然的差异 | 选择机制的十九项<br/>绑的东西决定时间点，以及由此而来的四项后果<br/>各套机制在五件事上的写法<br/>并存的几套壳 | 事实 |
| 三 | 不统一做决定的时间点 | 一套机制管不了三种时间点<br/>vLLM IR 统一了什么、代价是什么<br/>上游的理由 | 事实，末尾一条主张 |
| 四 | 契约 | 各类算子的参考语义与容忍度写在哪<br/>主张与它解决的问题<br/>代价与阻力 | 事实加主张 |
| 五 | 选择协议 | `qkv_proj` 的一次选择留下了什么<br/>协议的四个环节<br/>每步才定的选择点<br/>代价与阻力 | 事实加主张 |
| 六 | 树外登记 | v0.35.0 里插件面对的十三个入口<br/>硬件厂商在 RFC 里的意见<br/>三种扩展点<br/>交付方式不纳入统一 | 事实加主张 |
| 七 | 头部模型与长尾模型分轨 | 两份 RFC<br/>v0.35.0 里的三种模型定义<br/>两轨共用什么<br/>分轨的代价 | 事实加主张 |
| 八 | 总图与逐项对照 | 三层的总图<br/>现状与主张的对照表 | 主张 |
| 九 | 这套主张站不住的地方 | 六条反对意见与未解决的问题 | 对主张的反驳 |
| 十 | 本文小结 | 含一份对照清单 |  |
| 十一 | 自测 | 7 道题 |  |
| 十二 | 附录 | 十一套选择机制的类名、参数名与出处 | 事实 |

Table: 本文的章节安排

## 二、现状里的差异：必然的与偶然的

> **读 vLLM 源码的人觉得选择机制乱，这些差异里哪些有理由、哪些没有？[^q2]**

### 1. 选择机制的十九项

[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)比较了十九项：三张表共十七行选 kernel 或实现（构造或加载时定、编译期或每步定、训练侧），另有两套不选 kernel，单列一张表。表里 LoRA、线性注意力与 SSM、MoE 层各占两行，因为它们各绑两样东西，分两个时间点定。属于 vLLM v0.35.0 的十六项是：

- 选 kernel 或实现的十四行，来自十一套机制：
  - `CustomOp`；
  - vLLM IR 的优先级表（已弃用）；
  - 低比特线性层的候选表；
  - LoRA（两行：构造 LoRA 管理器时按平台定 `PunicaWrapper`，每步重建编号表）；
  - attention 后端；
  - 线性注意力与 SSM（两行：构造层时按层类型定后端、在层的构造函数里定 prefill kernel，每步按 batch 的组成选 decode kernel）；
  - MoE 层（两行：构造时选专家实现，每步查分块参数）；
  - all-reduce；
  - 通信与 GEMM 的重叠（`GemmRsAr` 在启动、构造、每次调用三处各查一部分）；
  - 采样（有草稿 token 时整批走 `RejectionSampler`，否则在融合与分步之间选）；
  - 编译期的[融合 pass](# "tip: 编译时在计算图上找到一段固定的算子模式，换成一个手写的融合 kernel 的图变换。")；
- 和它们正交的两项：`PluggableLayer` 换的是整个层的类，按硬件分开的模型目录换的是整个模型的实现。

训练侧那张表的三行：PyTorch 的优化器、Megatron-LM 的优化器、[Transformer Engine](# "tip: 简称 TE，NVIDIA 的 Transformer 训练加速库，提供 FP8 训练与融合算子。") 的 FP8 训练 recipe。本文讨论的是推理引擎的算子层，下面的表只列 vLLM 的十一套机制，训练侧在用得上的地方作对照。

每一项都要回答同样的几个问题：候选在哪登记、谁声明能力、部署者怎样覆盖、选不到时怎么办、结果怎样观测（那一篇的第四章逐项列了），再加上「绑什么」和「什么时候定」（三张选择机制表）。vLLM 的十四行里这几列几乎没有两行相同。本章把这些不同分成两类。

### 2. 必然的差异：绑的东西决定时间点

一个实现**绑**了什么，指它正确运行所依赖的、自己之外的东西（[「绑了什么，决定什么时候能定」](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定)）。绑的东西和时间点的对应关系是硬约束：

| 绑什么 | 什么时候定 | v0.35.0 里的选择点 | 为什么挪不动 |
|---|---|---|---|
| 各实现互不兼容的持久布局 | 最晚在构造或加载时，只定一次 | 低比特线性层的 kernel<br/>attention 后端<br/>MoE 的专家实现 | 选中之后权重被重排成这个 kernel 的布局，KV cache 按这个后端的要求分配；换实现要重排或重新分配 |
| 层类型 | 构造层时，随层类一起定 | 线性注意力与 SSM 的后端 | 层类用 `mamba_type` 说自己是哪一种，模型结构一定，后端就定了 |
| 一块常驻的缓冲区 | 启动时，只定一次 | 通信与 GEMM 的重叠：`GemmRsAr` 走 RS 还是 AR 模式 | `partial` 是按 `max_num_batched_tokens` 建的一块对称内存，一个 worker 进程只建一份，只绑一种模式 |
| 本步属性 | 最早到调用时 | all-reduce<br/>通信与 GEMM 的重叠：用不用融合 kernel<br/>采样：普通采样还是拒绝采样，融合还是分步<br/>MoE 的分块参数<br/>LoRA 的编号表<br/>线性注意力与 SSM 的 decode kernel | 消息多大、这一步有多少 token、这一批里有没有带 seed 或带草稿 token 的请求、每个 token 挂哪个 adapter、batch 里是纯 decode 还是混着 prefill，调用之前不知道 |
| 图的形状 | 编译时 | 融合 pass | 模式要在图上匹配，有图的时候才能定 |
| 什么都不绑 | 哪个时间点都行 | `CustomOp`<br/>vLLM IR<br/>LoRA 的 `PunicaWrapper` | 输出只由这一次的输入决定；LoRA 的 wrapper 一个平台只有一种，选的只是平台 |

Table: 绑的东西与做决定的时间点（vLLM v0.35.0，依据《多实现的选择与回退》的三张选择机制表）

![八个选择点各能在哪一刻定](/img/in-post/an-ideal-operator-selection-layer-bind-time.svg)

**说明**：

- 「太早」指决定要用的输入那时还不存在。启动时不知道下一步有 5 个 token 还是 300 个，也就不知道 all-reduce 的消息有多大；
- 「太晚」指依赖它的东西已经建好。换线性层的 kernel 要重排全部权重，不能每步做一次；
- MoE 占两行，因为它绑两样东西：专家权重的布局在构造时定，本步的 token 数到调用时才知道。

线性层和 all-reduce 的差别，用几个数就能看出来：

![换线性层的 kernel 要重排权重，换 all-reduce 的实现不用（布局是示意）](/img/in-post/an-ideal-operator-selection-layer-repack.svg)

**说明**：

- kernel A 要求权重按行放，kernel B 要求按列放。选中 A 之后，显存里是 1、2、3、4、5、6、7、8；这时直接换成 B，它把第二个格子当成第二行的第一个数，算出 `[4, 6]`，正确结果是 `[3, 11]`。不会报错，只是数错了；
- 要换成 B，得先把权重重排成 1、5、2、6、3、7、4、8。例子里是 8 个数，Llama 3 8B 的 4 bit 权重约 4 GB，所以只在加载时排一次；
- all-reduce 的两个实现读写同一个普通张量，这一步用 A、下一步用 B，结果都是 `[11, 22, 33, 44]`。所以它能每次调用重新选。

这条约束有两个反过来的验证：

- ROCm 上的 `RDNAHybridW4A16LinearKernel` 是低比特线性层里唯一能在运行中切换 kernel 的例子，因为它的两个 kernel 读同一份缓冲区；
- 线性注意力与 SSM 层的递推状态每步原地覆盖，prefill 和 decode 的几个 kernel 读写同一份状态槽位，所以 prefill 的 kernel 在构造时定，decode 的 kernel 能每步按 batch 的组成换（[《多实现的选择与回退》的「各套机制一览」](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)）。

能不能晚定，看的是候选之间布局是否相同，不是看算子属于哪一类。LoRA 是另一种情形：每步变的是数据，不是实现。adapter 的 A、B 拷进启动时就分配好的槽位，编号表告诉 kernel 每个 token 用哪个槽位，kernel 不换（[「各套机制一览」](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)）。

时间点不同，还会带出四项同样有理由的差异：

1. **有没有必定成功的兜底**。[有兜底的那几套，要么什么都不绑，要么绑本步属性，要么几个候选读写同一份状态](/multiple-implementations-selection-and-fallback.html#4-选不到时怎样)：参考实现和首选实现读写同样的数据，换过去不用动别的东西。线性注意力与 SSM 的 kernel 属于最后一种，表尾是 Triton 写的通用实现。绑持久布局的三套都没有兜底，因为一个什么都能做的实现意味着一种通用但慢的布局；给 W4A16 加解量化兜底，`qkv_proj` 一次 decode 调用的权重访存下限约为原生 kernel 的 8.8 倍（[「兜底有多贵」](/multiple-implementations-selection-and-fallback.html#4-兜底有多贵)）；
2. **能力检查要不要拆开**。每次调用才定的选择点，检查在热路径上，所以 all-reduce 把探测硬件放在启动时（结果存进 `disabled`），每次调用只剩几次比较（`should_*`）。通信与 GEMM 的重叠拆成三级：启动时 `maybe_init_gemm_rs_ar` 查平台、dtype 和 TP 卡数，构造时每个投影层 `can_run`，每次调用 `should_run` 只看 token 数。构造时只选一次的 MoE 专家实现把全部检查写在一个 `is_supported_config` 里，没有这个压力；
3. **没被选中的候选要不要常驻**。每步才定的选择点在启动时不知道之后会遇到多大的消息，每个候选的缓冲区都要建好（[《通信算子——all-reduce 及其与计算的重叠》的「每次才选要付的代价」](/communication-operators-all-reduce-and-overlap.html#4-每次才选要付的代价)）。`GemmRsAr` 的 `partial` 也是这样，开了就按最大 token 数占着；
4. **结果用什么方式观测**。一次性的选择可以打日志；每步的选择不能每步打日志，开了 [CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放。重放时不执行 Python，所以图内的 Python 判断只在捕获时执行一次。") 时图内的判断只在捕获时执行。

### 3. 偶然的差异：同一件事的不同写法

除掉上一节，十四行里剩下的差异是同一件事在各处的不同写法。下图把 vLLM 里选 kernel 的十一套机制按时间点分组（LoRA、线性注意力与 SSM、MoE 各自的两行合成一行）。看「构造时」那一组：六套机制都是启动时选一次，三列的写法却各不相同，这些不同没有理由。每套机制的具体类名、参数名和出处在[附录](#十二附录十一套选择机制的写法)。

![十一套选择机制在三件事上的写法](/img/in-post/an-ideal-operator-selection-layer-eleven.svg)

**说明**：

- **能力声明的形式**：融合 pass 靠模式匹配，这是它绑图的形状决定的。其余十套有五种形式：
  - 返回（能否，理由）的二元组：线性层、MoE；
  - 返回理由列表：attention；
  - 返回布尔值：IR、all-reduce、通信与 GEMM 的重叠；
  - 调用方判断：采样；
  - 没有声明：`CustomOp`、LoRA。

  线性注意力与 SSM 不在其中任何一种：它的检查写在层的构造函数里，不在 kernel 旁边，一套机制里混着「只返回选中的名字」「返回一条理由或 `None`」「直接抛错」三种写法。上一节说过，检查要不要拆成启动时和每次调用两半是有理由的；返回值带不带理由、理由用什么类型装，没有理由；
- **覆盖入口分布在七处**：五个配置类 `KernelConfig`（`--linear-backend`、`--moe-backend`、`--ir-op-priority`）、`AttentionConfig`（`--attention-backend`）、`MambaConfig`（`--mamba-backend`、`--mamba-prefill-backend`）、`CompilationConfig`（`custom_ops`、`pass_config`）、`ParallelConfig`（`disable_custom_all_reduce`），`VllmConfig.additional_config` 这个字典（`--gdn-prefill-backend`），以及环境变量。LoRA、通信与 GEMM 的重叠、SSM 的 decode kernel 只有环境变量。能做到的程度也不同：写完整顺序的只有已弃用的 IR，其余只能指定一个、过滤、删候选或开关候选，线性注意力与 SSM 的后端连指定一个都不行。[只能删、不能排的表](/multiple-implementations-selection-and-fallback.html#3-候选登记在哪部署者能改什么)没有办法让 Marlin 排在 Machete 前面而又保留 Machete 作后备；
- **选中结果的日志级别**：线性层、attention、MoE 专家实现这三项只做一次、影响最大的选择，结果都在 debug 级，默认的 INFO 级别下看不到。反过来，LoRA 的 wrapper、GDN prefill 与 Mamba2 单步的 kernel、GEMM-RS 开没开都在 info 级，其中 LoRA 一个平台只有一种实现。日志级别跟选择的分量没有关系。各套日志的句式各不相同，要回答「这一层到底跑的哪个 kernel」，得[按机制到不同的对象上去读](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)；
- **成功时为什么没选更靠前的**：线性层成功时把已经记下的拒绝理由丢弃，attention 在 debug 日志里列出每个被拒后端的理由，MoE 每拒绝一个专家类记一条 debug。三套都是「构造时选一次」，时间点相同，做法不同。GDN prefill 的那条 info 日志记了部署者要的是什么（`requested=`）和实际选了谁，没选更靠前的原因不记；
- 图里没有列「全被拒时怎么办」。这一项的差异大部分属于上一节（有没有兜底），偶然的部分是报错的类型和内容：线性层和 attention 抛 `ValueError` 并附每个候选的理由，MoE 的多数 oracle 抛 `NotImplementedError`，消息不带理由。同一类算子里也不一致：GDN 显式指定的 `flashinfer`、`cutedsl` 不满足条件时告警、退回 Triton，Mamba2 的开关不满足条件时抛 `ValueError`。两者的 kernel 都读写各自层里共用的状态槽位、都有 Triton 写的通用实现，时间点也相同。

### 4. 同一类事并存的几套壳

「把一个层接到各平台的实现上」这件事，v0.35.0 里有四套基类或机制在做：

| 壳 | v0.35.0 里的数量 | 做什么 | 现在的状态 |
|---|---|---|---|
| `CustomOp` | 44 个子类 | 一个平台一个 `forward_*` 方法，构造层时选一个 | 在用；RFC #42770 说它留给已有的模型 |
| vLLM IR | 5 个算子 | 参考实现加优先级表，可推迟到编译时选 | 已弃用，计划迁回 `CustomOp` 分发后删除 |
| `PluggableLayer` | 20 处 `@PluggableLayer.register` | 层实例化时把整个类换成插件登记的 | 在用 |
| `vllm/model_executor/hw_agnostic/` 下的另一个 `CustomOp` | 2 个子类（`RMSNorm`、`SiluAndMul`） | 同名的基类，带自己的一张树外注册表；`VLLM_USE_HW_AGNOSTIC=1` 时 [Transformers 建模后端](# "tip: vLLM 加载模型的一条路径：不用 vLLM 自己重写的模型文件，直接复用 Hugging Face Transformers 里的模型定义。")从这里取层 | 在建 |

Table: 把层接到各平台实现上的四套壳（vLLM v0.35.0）

**说明**：

- 数量的出处是[《无状态小算子——RMSNorm、激活与 RoPE》的「CustomOp 的机制」](/stateless-operators-rmsnorm-activation-and-rope.html#2-customop-的机制注册构造时选方法调用)和[《多实现的选择与回退》的「PluggableLayer 与按硬件分开的模型目录」](/multiple-implementations-selection-and-fallback.html#6-pluggablelayer-与按硬件分开的模型目录)；
- 四套壳并存，一部分是过渡期的状态：H100 上不开编译时，一次 RMSNorm 调用要穿过 `CustomOp` 选方法、IR 选实现、PyTorch Dispatcher 选设备上的 kernel 三层，中间那层正在被拆掉；
- 另一部分是有意的隔离。第四套壳来自 [RFC #44219](https://github.com/vllm-project/vllm/issues/44219)，它要求硬件无关的模型定义不影响硬件专属的模型定义，所以另起了一套基类和注册表；
- 隔离的代价落在[树外](# "tip: out-of-tree，简称 OOT，指不在 vLLM 主仓库里、以插件形式提供的硬件平台，例如昇腾的 vllm-ascend、Intel Gaudi 的 vllm-gaudi。")插件上。两张注册表都用类名作键，互不相通：插件给树内的 `RMSNorm` 登记的替换类，在硬件无关的路径上不会被用到。`hw_agnostic/custom_op.py` 的 `_class_to_instantiate` 遇到这种情况只打一条警告，文档字符串写的是这个替换类「would never be used」。

### 5. 小结

- **必然的**：做决定的时间点，以及由它带出的四项差异（有没有兜底、能力检查拆不拆、候选要不要常驻、用日志还是计数观测）。这些由算子绑了什么决定，改不了；
- **偶然的**：候选怎样登记、能力声明返回什么、覆盖入口放在哪、选中结果打在哪一级、成功时留不留拒绝理由、报错带不带理由、指定的实现不满足时告警退回还是报错。时间点相同的几套机制在这些事上也各不相同，同一类算子（GDN 与 Mamba2）里也不一致；
- **并存的壳**：一半是过渡，一半是有意的隔离，代价由插件承担。

后面各章的主张只针对后两类。

## 三、不该统一的：做决定的时间点

> **什么都不绑的小算子曾经有一层专门的统一机制，它解决了什么、代价是什么，为什么仍被撤掉？[^q3]**

### 1. 一套机制管不了三种时间点

设想把 vLLM 的十四行合成一套机制，它要在某个时间点做决定：

- 定在构造时，all-reduce、采样和通信与 GEMM 的重叠进不来，它们要的输入那时还不存在；
- 定在每次调用时，线性层和 attention 进不来，它们选中之后改写的权重和 KV cache 不能每步重排；
- 让这套机制「分阶段」，每个阶段处理一类，那它就是几个选择点共用一个名字。

MoE 层是第三种情况的现成例子。它既绑专家权重的布局，又绑本步的 token 数，v0.35.0 把它[拆成两次定](/multiple-implementations-selection-and-fallback.html#3-一次启动里的先后)：构造时由 oracle 选专家实现，每步由 `try_get_optimal_moe_config` 查分块参数。两次决定的输入、候选和覆盖方式都不同，写成两处是如实反映了它绑了两样东西。v0.35.0 里这样拆开的不止 MoE：

- LoRA 构造时按平台定 `PunicaWrapper`，每步重建编号表；
- 线性注意力与 SSM 构造层时按层类型定后端、定 prefill kernel，每步按 batch 的组成选 decode kernel；
- 通信与 GEMM 的重叠在启动时定能不能用、走哪种模式，构造时定每个投影层能不能用，每次调用按 token 数定融不融。

v0.35.0 里没有一套机制试图覆盖全部时间点。离「统一」最近的一次尝试范围要小得多：只统一什么都不绑的那一类。

### 2. vLLM IR 统一了什么

vLLM IR（`vllm/ir/`）在 `CustomOp` 和各家 kernel 之间加了一层，做了三件事（[《无状态小算子——RMSNorm、激活与 RoPE》的「vLLM IR 的思想」](/stateless-operators-rmsnorm-activation-and-rope.html#4-forward_native-里的-iropsrms_normvllm-ir-的思想)）：

1. 每个算子一份只用 PyTorch 原语写的参考实现，它同时是这个算子的语义；
2. 各家实现用 `register_impl` 登记在算子名下，登记时声明在哪些平台可用、能处理哪些参数；
3. 一张按平台给默认值的优先级表决定用哪个，开编译时在图上逐节点替换（[lowering](# "tip: 把高一层的表示换成低一层的具体实现。这里指把图里的 IR 算子节点换成某个实现的调用。")），不开编译时每次调用沿表找一遍。

按[四个条件](/multiple-implementations-selection-and-fallback.html#2-各套机制对照四个条件)衡量，它是 v0.35.0 里满足得最多的一套：有序候选、部署者能写完整顺序，实现自声明能力且两类检查分开，表尾必有 `native`，最终的优先级表打在 info 级。它的测试也是各套里最省事的：`tests/kernels/ir/test_layernorm.py` 的 `test_impls` 遍历当前平台可用的每个实现，新实现登记上就自动进入四项比对（[「每个实现和参考实现做的四项比对」](/stateless-operators-rmsnorm-activation-and-rope.html#2-每个实现和参考实现做的四项比对)）。

### 3. 这一层的代价

| 代价 | v0.35.0 里能看到的 |
|---|---|
| 调用路径多一层 | H100 上不开编译时，一次 RMSNorm 调用经过三层选择：`CustomOp` 选方法、IR 选实现、PyTorch Dispatcher 选设备上的 kernel |
| 多一批编译 pass | `vllm/compilation/passes/ir/` 下有三个 pass 文件：`lowering_pass.py`、`inplace_functionalization.py`、`clone_elimination.py` |
| 别的机制要跟着它改 | `passes/fusion/` 下 8 个文件的匹配模式写在 IR 算子上<br/>编译缓存键要把各算子的优先级表和每个实现所在源文件的哈希算进去 |
| 迁移慢 | 这层机制 2026-03-31 加入<br/>v0.28.0（2026-08-24）时 `vllm/ir/ops/` 下有 2 个算子<br/>v0.35.0（2026-12-08）时有 5 个；同一版本里 `CustomOp` 的子类是 44 个 |

Table: vLLM IR 这一层的代价（vLLM v0.35.0）

后两行的出处是本系列[《算子的准入与生命周期》的「一次进行中的弃用：vLLM IR」](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)和[《算子的运行与排障》的「编译器要什么」](/operator-runtime-and-troubleshooting.html#四编译器要什么)一章。五个算子是 `rms_norm`、`fused_add_rms_norm`、`gelu_and_mul_sparse`、`rotary_embedding`、`rotary_embedding_query_only`。

### 4. 上游给出的理由

弃用的第一步是 [PR #63371](https://github.com/vllm-project/vllm/pull/63371)（2026-10-23 合并），它的描述只说这是「the first step toward removing vLLM IR」，没有写理由。理由在更早的 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（WoosukKwon，2026-05-15）和它下面的讨论里，能引的原话有三处：

1. RFC 的动机一节：「We were overly reluctant to modify model code directly for op fusion and kernel dispatching. Instead, we accumulated abstractions and compiler passes that ultimately made the code opaque and hard to optimize.」
2. RFC 讲 `CustomOp` 与 vLLM IR 的一小节：有了写在模型代码里的手工融合和按硬件分开的模型代码之后，「there is little reason to further develop the `CustomOp` and vLLM IR abstractions」；
3. WoosukKwon 2026-05-28 在讨论里回复「保留 IR 的优先级参数，方便不改代码就换 kernel 做对比」的意见：「All RoPE and RMS Norm ops in recent models (e.g., DS V3.2/V4) are fused with other ops, so these ops are (almost) never executed alone. Therefore, I think such a dispatching option only causes confusion to users. In addition, as you know, the fusion pattern changes over time (e.g., allreduce_rms -> allreduce_rms_quant -> moe_combine_allreduce_rms -> ...), which makes the standardization nearly impossible.」

第三处最具体，画出来是这样：

![小算子融进别的算子以后，单独给它排的优先级没有对象](/img/in-post/an-ideal-operator-selection-layer-vanishing-op.svg)

**说明**：

- 分开写时，部署者写 `--ir-op-priority` 把 `rms_norm` 排成别的顺序，图里那个 RMSNorm 就换一个实现；
- 融合之后，模型代码里没有单独的 `rms_norm` 了，同样的参数照样能写，但换不到任何东西。这就是 WoosukKwon 说的「只会让用户困惑」；
- 后三行是他举的三个融合名。每换一种融合就是一个新算子，给 `allreduce_rms` 登记的实现，到 `allreduce_rms_quant` 用不上，得重新写、重新登记。

讨论里也有不同意见。同一天 ProExpertProg 回复：「By naming the fusions you're directly showing how the op names could work, so I think "nearly impossible" is an exaggeration.」BadrBasowid 指出，一个融合算子有多个实现时，手工逐层挑最好的很难，最后需要某种自动选择的包装，「which starts to look very similar to IROps」。

### 5. 主张：选择点的个数由绑的东西决定

> [!IMPORTANT] 主张一：不做一套管全部算子的选择机制
> 一个算子层里选择点的个数应当由「绑什么」决定：绑持久布局的在构造或加载时选一次，绑本步属性的每次调用选，绑图的形状的在编译时选，什么都不绑的任选一个时间点。同时绑两样的拆成两个选择点，各用各的输入。不为了「看起来是一套」把它们合进同一个调用入口。

这条主张的依据是第 1 节的约束，不是 vLLM IR 的弃用。IR 没有尝试统一时间点，它的弃用能说明的是另外两件事：

- 一层设计得不差的选择机制，只要改变了调用路径、带进来自己的 pass，上一级结构一变（融合写进模型代码，被选的算子不再单独出现），它就从收益变成成本；
- 抽象的成本不只在它自己的代码里。融合 pass 的模式、编译缓存键、测试目录、CI 步骤都跟着它长，撤掉时要[沿引用链倒着拆](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)。

后面三章的主张都带着这两条限制：不改变调用路径，不引入新的中间表示和 pass。

## 四、该统一的底座之一：契约

契约指一个算子「算出什么才算对」的约定：参考语义、容忍度，以及用它们验证实现的测试。数值契约本身的内容（规约顺序、批不变、精度格式）见本系列的[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)，本章只讨论它**写在哪、谁来用**。

### 1. 现状：参考语义与容忍度写在哪

| 算子类 | 参考语义是什么 | 容忍度写在哪、取多少 | 新实现怎样进入比对 |
|---|---|---|---|
| IR 算子（`rms_norm` 等 5 个） | 生产代码里原语写的 `native` | `vllm/ir/tolerances.py`，按数据类型：bf16 是 `atol` 1e-3、`rtol` 1.6e-2 | 自动：`test_impls` 遍历登记的实现 |
| `CustomOp` 的 RMSNorm | 层自己的 `forward_native` | `tests/kernels/core/test_layernorm.py` 的 `test_rms_norm`：`atol`、`rtol` 都是 1e-2，各数据类型相同 | 手写用例 |
| 低比特线性层 | 激活乘解量化后的权重，`torch.matmul` | 各 kernel 的测试文件：<br/>Marlin 是相对平均误差小于 0.04<br/>Machete 是 `rtol` 0.1<br/>Triton W4A16 是 `rtol`、`atol` 都 0.01 | 每个 kernel 一个测试文件 |
| LoRA | 逐 adapter 的矩阵乘循环 | `tests/lora/utils.py` 的 `assert_close`：fp16、bf16 是 `rtol`、`atol` 6e-2，fp32 是 1e-2<br/>`test_layers.py` 的 `TOLERANCES` 另一套：bf16 是 `rtol` 3e-2、`atol` 2e-2 | 每种 kernel 一个测试文件（`test_punica_ops.py`、`test_punica_xpu_ops.py` 等） |
| attention 后端 | 连续的 K、V 上用 `flex_attention` 加因果掩码 | `tests/v1/attention/test_attention_backends.py`：默认 `atol`、`rtol` 都是 1e-2；FP8 的 KV cache 放宽到 `atol` 不小于 6e-2、`rtol` 不小于 1e-1 | 写在测试文件里的 `BACKENDS_TO_TEST` 名单 |
| 线性注意力与 SSM | 逐 token 递推 | 各测试文件：`selective_state_update` 在 bf16 下 `rtol` 1e-2、`atol` 5e-2<br/>GDN 分块 prefill 对逐步 decode 是 `rtol` 6e-2、`atol` 1e-1<br/>分块 kernel 中途导出的状态要求逐位相等<br/>单步 kernel 除了输出还要比写回槽位的状态 | 每个 kernel 一个测试文件 |
| MoE 专家实现 | `tests/kernels/utils.py` 的 `torch_experts` | `test_modular_kernel_combinations.py`：`atol`、`rtol` 都是 3e-2；NVFP4 与 MXFP4 是 0.1 或 0.2 | 在 `mk_objects.py` 里加一行 `register_experts(...)` |
| all-reduce | 直接求和 | `tests/distributed/` 下各文件：不量化的实现要求逐位相等；对称内存是 `atol` 2.5、`rtol` 0.1 | 每个实现一个测试文件 |
| 采样 | 理论分布：过滤后 logits 的 softmax | 不是容忍度：卡方拟合优度检验，显著性水平 1e-6 | 手写测试类 |

Table: 各类算子的参考语义、容忍度与比对方式（vLLM v0.35.0）

出处：[《无状态小算子——RMSNorm、激活与 RoPE》的「测试与验收」](/stateless-operators-rmsnorm-activation-and-rope.html#八测试与验收)、[《低比特线性层》的「容忍度」](/low-bit-linear-layer-operators.html#2-容忍度)、[《LoRA》的「和谁比、容忍度」](/lora-operators.html#2-和谁比容忍度)、[《线性注意力与 SSM》的「和逐 token 递推比」](/linear-attention-and-ssm-operators.html#1-和逐-token-递推比)、[《attention 后端与 KV cache》的「正确性：和连续历史上的参考实现比」](/attention-backends-and-kv-cache-operators.html#1-正确性和连续历史上的参考实现比)、[《MoE 层（下）：选择、调参与接入》的「差多少算对」](/moe-layer-operators-selection-and-integration.html#2-差多少算对)、[《通信算子——all-reduce 及其与计算的重叠》的「和谁比，差多少算对」](/communication-operators-all-reduce-and-overlap.html#1-和谁比差多少算对)与[「测试怎么写」](/sampling-operators.html#3-测试怎么写)。

**说明**：

- **每一类都有参考语义**。把一份原语写的实现当基准、别的实现和它比，这个做法不挑机制：IR 的 `native`、`CustomOp` 的 `forward_native`、MoE 的 `torch_experts`、attention 测试里的 `flex_attention`、LoRA 的逐 adapter 循环、SSM 的逐 token 递推担的是同一个角色；
- **容忍度取值不同，多数有理由**。线性层几千项的累加顺序不同，MoE 层串了两次矩阵乘和一次激活，Machete 的 `atol` 随累加维度的平方根增长，采样根本不能逐值比较。这些差异属于第二章的「必然」；
- **容忍度写在哪，没有理由**。只有 IR 的五个算子把容忍度写在生产代码旁边、按数据类型成表；其余都是各个测试文件里的字面量。同一个 RMSNorm 用两套数：`tests/kernels/ir/` 下 bf16 用 `atol` 1e-3、`rtol` 1.6e-2，`tests/kernels/core/test_layernorm.py` 的 `test_rms_norm` 各数据类型都用 1e-2；而后一个文件里不带权重的 `test_rms_norm_weightless`，又用 `ir.ops.rms_norm.get_tolerance` 取前一套。LoRA 也一样，kernel 测试和层测试各写一套；
- **新实现进不进比对，取决于写在哪一套里**。IR 是登记了就进；MoE 要加一行；attention 的名单写在测试文件里，树外用 `register_backend` 登记的后端不在名单上；线性层每个 kernel 自己写测试。

两套容忍度会让同一份输出得到相反的结论。`assert_close` 允许的差是 `atol + rtol × |参考值|`，拿四个 bf16 的数代进去：

![同一份 RMSNorm 输出按两套容忍度判（输出是示意的数）](/img/in-post/an-ideal-operator-selection-layer-two-tolerances.svg)

**说明**：

- 第一个数 0.125 很小，`atol` 说了算：前一套只允许差 0.003，差了 0.0078，不通过；后一套允许差 0.0112，通过；
- 第四个数 2.0 较大，`rtol` 说了算，结论反过来：前一套允许差 0.033，差了 0.0312，通过；后一套只允许 0.03，不通过；
- 所以不能说哪一套更严。一个新 kernel 算得对不对，取决于它碰巧进了哪个测试文件。

### 2. 主张：契约跟着算子走，登记的实现自动进入比对

> [!IMPORTANT] 主张二：每个算子一份契约，写在算子旁边
> 不论哪一类算子，都应当有三样写在一处的东西：一份可执行的参考语义；按数据类型给出的容忍度，或者这类算子自己的判定方式（逐位相等、统计检验）；一个测试入口，对「登记在这个算子名下的全部实现」逐个比对。新实现登记上就进入比对，不需要再改测试文件。

它解决的具体问题有三个：

1. **容忍度被重复书写**。按硬件分开的模型目录里的融合算子也要和参考比。`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 里写的是 `tol = {"atol": 1e-3, "rtol": 1e-3 if dtype == torch.float16 else 1.6e-2}`，上面的注释叫它「House kernel-test tolerances」。这三个数和 `vllm/ir/tolerances.py` 默认表里 fp16、bf16 两行的数值相同，在这里写成了字面量；v0.35.0 里直接引用那张表的只有 `vllm/ir/op.py`。`vllm/ir` 删除之后，这张表的去处在 PR #63371 列的后续步骤里没有提；
2. **树外实现测不到**。插件登记的 attention 后端、线性层 kernel 不在主仓库的测试名单里，插件要自己抄一份参考实现和容忍度。契约成了算子的一部分，插件可以直接拿主仓库的参考语义和容忍度跑自己的实现；
3. **「一个算子」的边界有了定义**。WoosukKwon 说融合的组合一直在变、难以标准化。一份契约恰好回答「这两个融合算子是不是同一个」：参考语义相同就是同一个算子的两个实现，不同就是两个算子。

### 3. 代价与阻力

- **参考语义不等于兜底**。第二章说过，绑持久布局的选择点没有兜底是有理由的。契约里的参考语义只承担测试基准的角色，要不要同时登记成一个运行时的候选，由各选择点自己决定。attention 的参考实现需要一份连续的历史 K、V，放不进分页的 KV cache，本来也当不了候选；
- **判定方式不止一种**。容忍度表装不下采样（统计等价加严格的支撑集）、有损的 all-reduce（按量化档位给容忍度）和带递推状态的 kernel（输出和写回的状态都要比，中途导出的状态要逐位相等）。契约的形状只能统一到「参考语义、判定方式、测试入口」这三项，判定方式要允许是一段代码；
- **模型专属的融合算子，参考语义由谁写**。`moe_combine_allreduce_rms` 这类只在一两个模型里出现的组合，参考语义就是「几个已有算子的参考语义串起来」。写起来不难，难的是要求每个融合算子都交这一份；
- **容忍度集中以后改一处影响一片**。放宽 bf16 的默认值会同时放宽所有用默认值的算子。IR 的做法是默认值加逐算子的 `override_tolerance`，覆盖时要在算子文件里写明理由（[《数值契约与训推一致》的「容忍度表就是精度的账」](/numerical-contracts-and-train-inference-consistency.html#1-容忍度表就是精度的账)）。

## 五、该统一的底座之二：选择协议

> **不统一「什么时候选」，还能统一「怎么选」里的哪些东西？[^q4]**

### 1. 现状：`qkv_proj` 的一次选择留下了什么

H100 上 Llama 3 8B GPTQ 4 bit 的 `qkv_proj`，`choose_mp_linear_kernel` 沿 CUDA 的七个候选从前往后问：`CutlassW4A8LinearKernel` 拒绝，理由是 `CUTLASS W4A8 only supports FP8 (e4m3) activations`；`MacheteLinearKernel` 接受，选中。下图上半是这次选择的经过，下半左边是它现在留下的东西，右边是按本章的主张应当留下的（第 2 节细讲）：

![qkv_proj 的一次选择现在留下什么，按主张留下什么](/img/in-post/an-ideal-operator-selection-layer-record.svg)

部署者事后想回答三个问题，在 v0.35.0 里能拿到的是：

| 问题 | v0.35.0 里能拿到的 |
|---|---|
| 这一层选了谁 | 默认日志里没有<br/>debug 日志有 `Using … for mixed-precision linear`，每种 kernel 一行，不带层名<br/>逐层要读层对象的 `quant_method.kernel` |
| 为什么没选排第一的 | 没有：选择成功时 `failure_reasons` 随函数返回被丢弃<br/>只能把这一层的配置代进那个 kernel 的 `can_implement` 自己推 |
| 同一次部署里别的选择点选了谁 | attention 读 `Attention.attn_backend` 或打印模型<br/>MoE 读 `quant_method.moe_kernel`<br/>`CustomOp` 读 `_forward_method`<br/>LoRA 的 wrapper、GDN prefill 的 kernel 看 info 日志<br/>all-reduce、通信与 GEMM 的重叠、采样、SSM 的 decode kernel 某一次走了谁不记录 |

Table: H100 上 qkv_proj 的一次选择之后，部署者能查到的东西（vLLM v0.35.0）

出处：[《低比特线性层》的「确认选中了谁」](/low-bit-linear-layer-operators.html#3-确认选中了谁)和[《多实现的选择与回退》的「各套机制一览」](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)。按症状排查时要到几处不同的地方去查，见[《算子的运行与排障》的排障一章](/operator-runtime-and-troubleshooting.html#九按症状查)。

需要的零件 v0.35.0 里都有，只是各在各处：

| 零件 | 已有的写法 |
|---|---|
| 候选带着理由回答能不能做 | 线性层的 `is_supported`、`can_implement` 和 MoE 的 `is_supported_config` 返回（能否，理由）<br/>attention 的 `validate_configuration` 返回理由列表 |
| 平台检查与请求检查分开 | all-reduce 的 `disabled` 与 `should_*`<br/>IR 的 `supported` 与 `supports_args`<br/>通信与 GEMM 的重叠：启动、构造、每次调用三级 |
| 成功时也保留拒绝理由 | CUDA 上的 `get_attn_backend_cls` 全部求值，debug 日志列出每个被拒后端的理由<br/>NVFP4 选到模拟实现时的 warning 列出前面每个候选的理由 |
| 记下部署者要的和实际选的 | GDN prefill 的 info 日志 `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).` |
| 部署者写完整顺序 | 已弃用的 `--ir-op-priority` |
| 选择的输入进编译缓存键 | `envs.compile_factors()` 与 `VllmConfig.compile_factors()` |

Table: 选择协议的各个零件在 v0.35.0 里的先例

### 2. 主张：统一接口形状，不统一调用时机

> [!IMPORTANT] 主张三：各选择点共用一种接口形状
> 每个选择点仍然在自己的时间点、用自己的输入做决定。应当统一的是四个环节的形状：① 候选怎样声明能力；② 选择方返回什么；③ 结果记到哪里；④ 部署者怎样覆盖。统一的是数据的形状和它们的去处，不是一个所有调用都要经过的入口。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：选择协议统一的四个环节与留给各选择点的三件事（设计主张，不是 vLLM 现有结构）
flowchart TB
    subgraph LOCAL["留给各选择点的"]
        direction TB
        L1["<b>什么时候选</b><br/>• 构造层时、加载之后、编译时或每次调用"]
        L2["<b>请求里装什么</b><br/>• 层的配置、KV cache 的配置或本步张量的元信息"]
        L3["<b>全被拒时怎么办</b><br/>• 有兜底就告警回退，没有就报错"]
        L1 ~~~ L2
        L2 ~~~ L3
    end
    subgraph PROTO["协议统一的"]
        direction TB
        P1["<b>① 候选声明能力</b><br/>• 平台检查与请求检查分开<br/>• 不合格必须带一条理由"]
        P2["<b>② 选择方返回一条选择记录</b><br/>• 选中的候选<br/>• 排在它前面的每个候选和被拒的理由<br/>• 部署者的哪一项配置改变了结果"]
        P3["<b>③ 记录进同一处</b><br/>• 一次性的选择：启动时每个选择点一条 INFO 摘要，明细可查<br/>• 每步的选择：按候选计数"]
        P4["<b>④ 覆盖入口同一种写法</b><br/>• 按选择点的名字给一份有序名单和一份禁用名单<br/>• 名字不存在时报错"]
        P1 --> P2
        P2 --> P3
        P4 -- "作为选择方的输入" --> P2
    end
    LOCAL -- "到了自己的时间点，带着自己的请求调用" --> PROTO
```

```python title="选择协议里候选与选择记录的形状（设计示意，不是 vLLM 的代码）"
@dataclass
class Verdict:
    ok: bool
    reason: str | None = None        # ok 为假时必填


class Candidate(Protocol):
    name: str

    def supports_platform(self) -> Verdict:
        ...

    def supports(self, request) -> Verdict:
        ...


@dataclass
class SelectionRecord:
    point: str                        # 选择点的名字
    subject: str                      # 被选的对象
    chosen: str | None
    rejected: list[tuple[str, str]]   # （候选名，理由）
    overridden_by: str | None
```

**说明**：

- `supports_platform` 是进程内不变的检查，启动时求值一次；`supports` 是随层或调用变化的检查。每步才定的选择点在热路径上只调后一个，并且它只读张量的元信息。这是 all-reduce 的 `disabled` 加 `should_*` 的分法，换了统一的名字和返回类型；
- `Verdict` 就是线性层和 MoE 已经在用的（能否，理由）二元组。attention 的理由列表可以拼成一条，IR、all-reduce 和通信与 GEMM 的重叠的布尔值要补上理由；
- `SelectionRecord.point` 是选择点的名字，例如 `linear/mixed_precision`、`attention`、`moe/fp8`；`subject` 对一次性的选择是层名，对每步的选择是输入的分桶（例如消息大小的区间）；
- `rejected` 只收排在 `chosen` 前面的候选。要填满它，选择方得像 CUDA 上的 attention 那样对前面的候选都求值，不能首个命中就返回并丢掉理由。

开篇例子的那一次选择，按这个形状留下的就是第 1 节图里右下的四行：`point` 是 `linear/mixed_precision`，`rejected` 里只有一项，`CutlassW4A8LinearKernel` 和它自己给的理由；部署者没有设 `--linear-backend`，也没有设 `VLLM_DISABLED_KERNELS`，所以 `overridden_by` 为空。排在 `MacheteLinearKernel` 后面的五个候选不收，它们没有输给谁，只是没轮到。

它解决的具体问题：

1. **「为什么没选更靠前的」有了答案**，不用把配置代进 `can_implement` 手推；
2. **一次部署的全部选择在一处**。Llama 3 8B 有 32 层，每层的线性层、attention 各一条记录，加上 `CustomOp` 的启用情况，启动结束时可以打成一张表或导出成一个文件，排障时不用按机制到五种对象上去读；
3. **覆盖入口不用逐个学**。现在换线性层 kernel 用 `--linear-backend` 加一个环境变量，换 attention 用 `--attention-backend`，开关 all-reduce 的候选用另一组环境变量。有序名单加禁用名单的写法能表达「Marlin 排在 Machete 前面，保留 Machete 作后备」，现有的入口表达不了；
4. **拼错的名字会报错**。`VLLM_DISABLED_KERNELS` 里拼错的类名不报错，只是什么都没禁掉（[《多实现的选择与回退》的「写在环境变量里」](/multiple-implementations-selection-and-fallback.html#3-写在环境变量里)）。名单按选择点登记过的候选名校验，就能在启动时发现；
5. **写在层里的 kernel 选择有了名字**。线性注意力与 SSM 的后端由层类型一对一决定，不需要选；后端之下选 kernel 的地方有四处（GDN prefill、GDN decode、Mamba2 prefill、Mamba2 单步），都写在层的构造函数或前向里，检查也在层里，返回形式三种，覆盖入口分在 `additional_config`、`MambaConfig` 和两个环境变量里。按协议，这四处各是一个有名字的选择点，各 kernel 是候选，自己带理由地声明能力；部署者用同一种有序名单和禁用名单覆盖，不用分别找命令行参数、`additional_config` 和环境变量。

编译缓存键这一条，v0.35.0 已经做到：`vllm/envs.py` 登记的环境变量和 `VllmConfig` 的编译因素都在键里，开关一变缓存就失效。主张里只需要保持这一点：新的覆盖入口放在配置里，随配置进键，不另开不进键的旁路。

训练侧有一处选择在形状上已经接近这个协议：Transformer Engine 的 FP8 训练 recipe（[《多实现的选择与回退》的「各套机制一览」](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)、[《FP8 训练算子：缩放系数从哪来》的「换传给 `autocast` 的对象」](/fp8-training-operators.html#1-te换传给-autocast-的对象)）。

- 候选是五个 recipe 类，平台给默认：不传 recipe 时 `get_default_fp8_recipe` 按算力选；
- 调用方覆盖：把 recipe 对象传给 `te.autocast`，几个 autocast 可以分段包住不同的层；
- 每个 recipe 一个硬件检查函数，进入 autocast 时由 `check_recipe_support` 调，不满足就抛 `RuntimeError`，消息写明要求的算力或 CUDA 版本；
- 没有兜底，因为换一种 recipe 就换了 scale 的算法，训练的数值跟着变。这正是协议把「全被拒时怎么办」留给各选择点的理由。

它也有协议要纠正的地方：默认值有两个来源。直接用 TE、不传 recipe 时，B200 上是 MXFP8；经 Megatron-LM、不设 `--fp8-recipe` 时是 delayed scaling。同一块卡、同一个「默认」，结果不同。

### 3. 每步才定的选择点怎样用这个协议

每步的选择点不能每次调用都产出一条记录再写日志。v0.35.0 里每步在候选之间选的有五处：all-reduce、通信与 GEMM 的重叠、采样（两次二选一）、MoE 的分块参数、线性注意力与 SSM 的 decode kernel。LoRA 的编号表也每步重建，但它换的是数据，kernel 不换，不算这里的选择点；它要记的只有启动时选了哪个 wrapper，那条 info 日志已经有了。协议在这里的落法是：

- 候选的 `supports` 每次调用求值，选择方不构造记录对象，只给「选择点、输入分桶、候选」这个三元组的计数器加一（下图）；
- 启动时照常产出一条一次性的记录：这个选择点有哪些候选通过了 `supports_platform`，哪些没有、为什么。all-reduce 现在的 info 日志（可用的候选列表）就是这条记录的一半，缺的是被排除的候选和理由；
- 开了 CUDA Graph 时，图内的选择只在捕获每张图时执行一次，计数器数到的是捕获次数。这时该记的是「每个捕获尺寸选了谁」，它是一次性的记录，可以走日志。重放了多少次由别的指标给。哪些 batch 走整图也因算子而异：混合模型里只要有一层 GDN，整图就只用于纯 decode 的 batch，混合 batch 里 decode kernel 的选择每步都真的执行，计数器在这里数到的才是执行次数（[《多实现的选择与回退》的「CUDA Graph 和编译会改变时间」](/multiple-implementations-selection-and-fallback.html#4-cuda-graph-和编译会改变时间)）。

以 all-reduce 为例，4 张 H100 上服务 Llama 3 8B，不开编译，每个 token 是 4096 个 bf16，共 8 KiB。每步取第一次 all-reduce 来数：

![五步 all-reduce 之后计数器的样子（设计示意；各档的范围取自 v0.35.0）](/img/in-post/an-ideal-operator-selection-layer-step-count.svg)

**说明**：

- 第 1、2、4 步是 decode，5 个 token、40 KiB，FlashInfer 接；第 3 步混进一段 prompt，300 个 token、2.3 MiB，超过 FlashInfer 的上限，vLLM custom 接；第 5 步 9.4 MiB，轮到 PyTorch 的对称内存；
- 五步之后只留下四个数：3、1、1、0。排障时看一眼就知道 custom all-reduce 有没有被用到，不用逐步打日志；
- NCCL 一直是 0，说明这个部署里没有一步的消息超过 32 MiB。哪天它开始涨，就是有别的实现没建起来或者消息变大了。

这一节没有先例可引。[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#2-各套机制做到了几条)指出每步的选择缺的是计数，v0.35.0 里没有实现；IR 的 lowering pass 在 `selected_impls` 里记了每个图节点选中的实现，旁边的 TODO 写的是把它写进编译调试目录，也没有做。

### 4. 代价与阻力

- **全部求值比首个命中多做几次检查**。对一次性的选择，这是启动时每层多几次 Python 函数调用：Llama 3 8B 有 32 层、每层 4 个线性层，CUDA 的 mixed precision 表有 7 个候选，全部求值最多是 896 次 `can_implement`。对每步的选择不适用，所以上一节只计数、不求值；
- **有序名单对每步的选择点意义有限**。all-reduce 判断链的先后编码的是「范围窄、范围内最快的往前放」，部署者改了顺序，窄范围的候选可能永远轮不到。这类选择点的覆盖入口只应当开放禁用名单；
- **每个候选都要补理由文本**。IR 的 `supports_args` 和 all-reduce 的 `should_*` 现在只返回布尔值，改成带理由要动每个实现；热路径上不能为了理由去拼字符串，理由得是预先建好的常量；
- **协议要有人维护**。`Verdict`、`SelectionRecord` 和选择循环一旦成了公共代码，九张线性层的表、九个 MoE oracle、attention 的选择器都依赖它，改它要所有选择点的维护者同意。第九章回到这一点。

## 六、该统一的底座之三：树外登记

### 1. 现状：插件面对的十三个入口

一个树外硬件插件想把自己的实现接进 vLLM，按想换的东西不同，要面对这些入口：

| 插件想换的东西 | 入口 | 形式 | 限制 |
|---|---|---|---|
| 平台本身 | [entry point](# "tip: Python 打包标准里的一种登记方式：一个包在安装信息里声明某个组下的可调用对象，别的包按组名找到并调用它。") 组 `vllm.platform_plugins` | 一个函数，返回平台类的完整路径 |  |
| attention 后端 | `Platform.get_attn_backend_cls` 与 `register_backend` | 方法返回类路径字符串<br/>装饰器登记到枚举里 | 基类的方法返回空字符串 |
| 线性注意力与 SSM 的后端 | 同一个 `register_backend`，加 `is_mamba=True` | 覆盖 `MambaAttentionBackendEnum` 的已有成员，或登记到 `CUSTOM` | 后端之下的 kernel 没有专门的入口，选法写在层的构造函数里 |
| 低比特线性层的 kernel | `register_linear_kernel` | 函数调用，参数是类、平台、表的类型 | 九张表里的八张<br/>只能追加到表尾 |
| LoRA 的 kernel | `Platform.get_punica_wrapper` | 方法返回类路径字符串 | 换的是整个 wrapper；一个平台一种，没有候选可加 |
| MoE 的专家实现 | `Platform.get_moe_backends` | 方法返回「名字到类」的字典，字典顺序就是优先顺序 | 只有 FP8 的 oracle 接了这个入口 |
| 一个 `CustomOp` 层的前向 | `forward_oot`，或 `CustomOp.register_oot` | 方法，或按类名登记的装饰器 | 所有插件共用 `forward_oot` 这一个分支 |
| 整个层的类 | `PluggableLayer.register_oot` | 按具体类名登记的装饰器 | 给基类登记的替换类不作用到子类上 |
| 硬件无关路径下的层 | `hw_agnostic` 目录里那个基类的 `register_oot` | 另一张注册表 | 登记在树内那张表里的替换类在这条路径上不生效 |
| all-reduce | `Platform.get_device_communicator_cls` | 方法返回类路径字符串 | 换的是整个 communicator<br/>`GroupCoordinator.graph_capture` 断言它是 `CudaCommunicator` 或 `XpuCommunicator` |
| Triton kernel | `Platform.register_triton_kernel_overrides` | 方法里调用 `vllm.triton_utils.dispatcher.register_kernels` |  |
| 融合采样 | 没有入口 | 要改树内的四处 |  |
| 通信与 GEMM 的融合 kernel | 没有入口 | 要改 kernel 文件、预热登记、`vllm/envs.py` 和模型代码 | 选择写在模型的前向里 |
| 整个模型 | entry point 组 `vllm.general_plugins` 里调 `ModelRegistry.register_model` | 函数调用 |  |

Table: 树外硬件插件接入实现的入口（vLLM v0.35.0）

出处：[《低比特线性层》的「登记：树内与树外」](/low-bit-linear-layer-operators.html#3-登记树内与树外)、[《attention 后端与 KV cache》的「登记」](/attention-backends-and-kv-cache-operators.html#5-登记attentionbackendenum-与-register_backend)、[《MoE 层（下）：选择、调参与接入》的「不改 vLLM 仓库：三个插件入口」](/moe-layer-operators-selection-and-integration.html#5-不改-vllm-仓库三个插件入口)、[《通信算子——all-reduce 及其与计算的重叠》的「不改 vLLM 仓库：换掉整个 communicator」](/communication-operators-all-reduce-and-overlap.html#3-不改-vllm-仓库换掉整个-communicator)与[「要改的四处」](/sampling-operators.html#1-要改的四处)、[《LoRA》的「加一种 LoRA kernel」](/lora-operators.html#6-加一种-lora-kernel)、[《线性注意力与 SSM》的「加一种新的这类层要实现什么」](/linear-attention-and-ssm-operators.html#6-加一种新的这类层要实现什么)、[《通信算子》的「打开，以及接一种新的融合 kernel」](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel)、[《多实现的选择与回退》的「PluggableLayer 与按硬件分开的模型目录」](/multiple-implementations-selection-and-fallback.html#6-pluggablelayer-与按硬件分开的模型目录)，其余几行对着 v0.35.0 的 `vllm/platforms/interface.py`、`vllm/model_executor/hw_agnostic/custom_op.py` 和 `docs/design/plugin_system.md`。已弃用的 IR 另有一组入口（`import_ir_kernels`、`register_impl`、`get_default_ir_op_priority`），不计在内。

**说明**：

- **入口有十三个，形式有四种**。表里出现的入口名一共十三个（平台插件的 entry point 组、五个平台类的方法、`register_backend`、`register_linear_kernel`、`forward_oot`、三处 `register_oot`、`ModelRegistry.register_model`），采样和通信与 GEMM 的融合 kernel 两行没有入口。四种形式是：覆盖平台类的方法并返回类路径字符串；覆盖平台类的方法并返回字典；调用一个登记函数；用装饰器按类名登记。四种形式对应的不是四种需求：往线性层的表里加候选是函数调用，往 MoE 的表里加候选是返回字典，两件事是同一件事；
- **覆盖面各有缺口**：线性层九张表缺一张，MoE 九个 oracle 只接了一个，线性注意力与 SSM 能换后端、后端之下的 kernel 没有专门的入口，采样和通信与 GEMM 的融合 kernel 没有入口；LoRA 只能整个换掉 wrapper；
- **位置由不得插件**：线性层只能追加到表尾，MoE 的树外候选排在树内的前面。两种规定相反，都没有给插件留「排在某个候选前面」的写法（下图）；
- **登记了还不一定用得上**：用 `CustomOp.register_oot` 登记的 `RMSNorm` 子类，要 `custom_ops` 里它的名字开着才走 `forward_oot`；开 Inductor 编译时默认是关的，而且名字要写类名 `RMSNorm`，写树内的 `rms_norm` 对不上（[《多硬件生态的形态与兼容》的「RMSNorm：登记插件的子类，确认开关打开」](/multi-hardware-ecosystems-and-compatibility.html#3-rmsnorm登记插件的子类确认开关打开)）；
- 本系列的[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html#3-模型层的四个扩展点)从插件作者的角度讲过其中四个入口怎样用。

![插件登记的候选排在哪：两种现状与主张](/img/in-post/an-ideal-operator-selection-layer-oot-position.svg)

**说明**：

- 左边是低比特线性层的 `mixed precision` 表。插件给 CUDA 加一个 W4A16 kernel，它排第八；H100 上 `MacheteLinearKernel` 排第二，它接受就结束了，插件的 kernel 登记成功却轮不到。部署者想用它，要用 `VLLM_DISABLED_KERNELS` 把前面能接的都禁掉；
- 中间是 MoE 的 FP8。插件的专家类先问，它接受就用它，树内的候选没有机会；
- 右边是第 3 节的主张：登记时写明位置，插件的 kernel 正好补在 Machete 接不了、本来要落到 Marlin 的那些层上。

### 2. 硬件厂商在 RFC 里的意见

RFC #42770 提出不再发展 `CustomOp` 之后，几家树外插件的维护者在讨论里说明了这些入口对他们的分量。

vllm-gaudi（Intel Gaudi）的 PatrykWo，2026-05-19：

> Today vllm-gaudi ships 19 models in-plugin and relies on `CustomOp.register_oot` / `PluggableLayer.register_oot` as the only seam to inject HPU kernels into the upstream shared model files. If `CustomOp` is removed before there's a replacement seam for OOT platforms, our only option is to fork all upstream models we care about. That's a maintenance cliff for us and a fragmentation cost for users.

HPU 是 Gaudi 加速器在 PyTorch 里的设备名。同一条评论里他列了这 26 处登记覆盖的范围（RMSNorm、9 种 RoPE、MoE 的方法类、FP8 与 INT8 的量化方法类、`RowParallelLinear` 等），并且问了一个上表答不了的问题：量化这条最重的路径走的是 `LinearMethodBase` 和 `FusedMoEMethodBase`，不是模型的 `forward` 直接调用的算子，「What replaces `register_oot` on the method-base classes?」

另一位树外插件的维护者 M-Ethereal，2026-05-21：

> My main request is just that OOT plugins keep a documented low-cost extension path at the layer/op/method level, instead of only having the option to fork or fully reimplement upstream models.

WoosukKwon 2026-05-28 回复，长尾模型可以保留现有的共用模型做法，条件是依赖保持最小（「as long as we can keep the dependency minimal (e.g., no vLLM custom pass)」），并说已相应更新 RFC。现在的 RFC 正文里，`CustomOp` 与 vLLM IR 那一节的「We will deprecate both and only keep the minimal part of it」一句是划掉的，后面接的是「We will keep them for legacy models」。

### 3. 主张：插件面对三种扩展点

> [!IMPORTANT] 主张四：树外登记收成三种形状
> 插件应当只面对三种扩展点，每种一个写法：① 往某个选择点加候选：同一个登记函数，参数是选择点的名字、候选和它相对已有候选的位置（例如「排在 Marlin 前面」），候选自带第五章的能力声明；② 换整个层的类：`PluggableLayer.register_oot` 现在的写法；③ 换整个模型：`ModelRegistry.register_model` 现在的写法。每个选择点都应当能从 ① 进入。

它解决的具体问题：

1. **缺口有了统一的补法**。线性层缺的那张表、MoE 没接的八个 oracle、线性注意力与 SSM 层里的 kernel、采样，补的都是「这个选择点接受树外候选」这一件事，不用各设计一个入口；
2. **插件登记的候选和树内候选走同一个循环**，自动得到第五章的选择记录和第四章的契约测试；
3. **PatrykWo 的问题有了答案的方向**：量化方法类内部的分派是一个选择点（低比特线性层、MoE 专家实现已经是），插件往选择点加候选，不需要换掉方法类本身。

②、③ 两种 v0.35.0 已经是一个写法，主张里没有改动。

通信与 GEMM 的融合 kernel 不在 ① 的范围里。它替代的是「一个线性层 + 一次通信」，只有模型代码知道哪个线性层后面跟着 reduce-scatter，所以选择写在模型的前向里，MiniMax-M3 还在 `should_run` 之外加了自己的 token 数门槛。调用它的模型（`kimi_k3`、`minimax_m3`、`deepseek_v41`）都在 `vllm/models/` 下按硬件分开的目录里，这是第七章说的头部一轨的写法：别家硬件要用自己的融合 kernel，得在自己那一份模型代码里调，不经过共用的选择点。

### 4. 交付方式不纳入统一

kernel 怎样打包和登记是两件事。v0.35.0 里 kernel 的交付方式有随 wheel 发布的扩展库（CUDA 的算子在 [stable ABI](# "tip: PyTorch 提供的一组跨版本保留的 C 接口。扩展只通过这组接口访问张量，编一次就能配多个 PyTorch 版本。") 的 `_C_stable_libtorch` 里）、运行时编译的 Triton 与 FlashInfer 的 [JIT](# "tip: just-in-time，运行时第一次用到才编译；对应的 AOT 是 ahead-of-time，构建时提前编译好。") 模块、pip 钉版本的外部包，各自的构建链和缓存方式不同（本系列[《依赖、构建与交付》](/dependencies-build-and-delivery.html#四jit-与-aot二进制在什么时候编出来)）。这些差异来自工具链，属于「必然」的一类，本文不主张统一。

要保持的只有一条已经成立的事实：CUDA 算子从 `_C` 扩展迁到 `_C_stable_libtorch` 时，命名空间仍然叫 `_C`，`torch.ops._C.rms_norm` 这个名字和它的 schema 没有动，调用它的代码一行不用改（[《无状态小算子——RMSNorm、激活与 RoPE》的「交付」](/stateless-operators-rmsnorm-activation-and-rope.html#6-交付sowheel-与-stable-abi)）。**契约和登记用的名字不随交付方式变**，是交付方式可以各自演化的前提。

### 5. 代价与阻力

- **扩展点是对外的承诺**。`docs/design/plugin_system.md` 的「Compatibility Guarantee」一节只承诺文档里列出的插件接口会保持可用，插件自己负责和目标版本兼容。入口收成三种，每一种的签名就更难改；
- **让插件指定位置，会让插件之间互相影响**。两个插件都要求排在第一，谁赢要有规则。v0.35.0 的规定（线性层一律表尾、MoE 一律在前）粗，但没有这个问题；
- **现有插件要迁移**。vllm-gaudi 一家就有 26 处 `register_oot`。PatrykWo 在同一条评论里要求的顺序是先有替代、再给一个版本的弃用期、最后删除，否则每个插件都要在同一个版本里重写。

## 七、头部模型与长尾模型分轨

> **模型代码按硬件分开以后，共用的算子层还剩下什么要共用？[^q5]**

### 1. 两份 RFC 定下的方向

**RFC #42770**（WoosukKwon，2026-05-15）对模型的开发方式做了三处改动，和算子有关的是前两处：不再依赖整图 `torch.compile`，融合直接写进模型代码（「fusion should be expressed directly in model code」）；模型代码按硬件厂商分开。分开的理由，RFC 的原话是：

> We pursued the unrealistic ideal of a single model definition that works well on every hardware. In practice, each hardware backend benefits from its own model implementation, since different hardware favors different fusion strategies.

以及共用一份定义的代价：「a change made for one backend can easily break or regress another」。

**RFC #44219**（zou3519，2026-06-01）是它的后续，针对的是其余的模型和硬件。它把前一份 RFC 服务的对象叫作用量最大的模型加最主流的硬件，自己要照顾的是另一头：

> There should be a hardware-agnostic model definition for all models that is maintained by the community in the core vLLM repository. Hardware backends can choose to use this model definition or they can choose to create their own model definition.

它列的要求里有两条和本文直接相关：「We should keep the CustomOp mechanism」，以及隔离，「these hardware agnostic model definitions should not affect the hardware-specific (e.g. nvidia cuda) model definitions」。

下文把这两头叫作**头部模型**（用量最大、值得按硬件各写一份的少数模型）和**长尾模型**（其余的模型，以及头部模型在其他硬件上）。两份 RFC 讨论里多位参与者都说这两条路是互补的，例如 M-Ethereal 2026-05-21 的评论：「So I see these two paths as complementary」。

### 2. v0.35.0 里的三种模型定义

tdoublep 2026-08-27 在 RFC #44219 下写了一份进展说明，把当时的状况概括为三种模型定义共用一批层。对着 v0.35.0 的目录，是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：vLLM v0.35.0 里的三种模型定义与它们取用的层（依据 RFC #44219 下 2026-08-27 的进展说明与 v0.35.0 的目录）
flowchart TB
    M1["<b>按硬件分开的模型目录</b><br/>• vllm/models/ 下 20 个模型<br/>• 19 个有 nvidia/，15 个有 amd/，2 个有 xpu/，1 个有 cpu/<br/>• 融合与分派直接写在模型代码里"]
    M2["<b>共用的模型定义</b><br/>• vllm/model_executor/models/<br/>• 128 个文件带 support_torch_compile 装饰器"]
    M3["<b>Transformers 建模后端</b><br/>• 模型定义取自 Hugging Face Transformers<br/>• 把其中的模块换成 vLLM 的层"]
    MK["<b>模型专属的层与 kernel</b><br/>• 放在各模型自己的目录里"]
    LY["<b>共用的层</b><br/>• vllm/model_executor/layers/<br/>• CustomOp、PluggableLayer 与各套候选表都在这里"]
    HA["<b>硬件无关的层</b><br/>• vllm/model_executor/hw_agnostic/<br/>• 自己的 CustomOp 基类，目前两个子类"]
    M1 --> MK
    M1 -- "仍然取用" --> LY
    M2 --> LY
    M3 --> LY
    M3 -- "VLLM_USE_HW_AGNOSTIC=1 且有对应的层时" --> HA
    classDef head fill:#fff3e0,stroke:#b45309
    classDef tail fill:#e3f2fd,stroke:#1565c0
    class M1,MK head
    class M2,M3,LY,HA tail
```

**说明**：

- 目录数的出处是[《无状态小算子——RMSNorm、激活与 RoPE》的「融合交给编译器，还是写进模型代码」](/stateless-operators-rmsnorm-activation-and-rope.html#4-融合交给编译器还是写进模型代码)。20 个模型一共 37 个厂商子目录；
- 「仍然取用」是那份进展说明的原话：「The flat models also include model and hardware specific layers and ops, but they do still consume these shared layers.」
- 两头对共用的层要求相反。同一份说明写道，按硬件分开的这一路想改掉层的实现、不再保证能被 `torch.compile` 编译，因为这样做头部模型的优化更快；树外插件和 Transformers 建模后端却靠编译得到性能。所以另起了一套硬件无关的层，要求可编译、可定制、与硬件专属的路径隔离；
- 长尾这一路的去向也在变。说明里写的是：之后模型要么走按硬件分开的目录，要么走 Transformers 建模后端，`vllm/model_executor/models/` 下的定义会逐步移除；
- 讨论末尾留着一个没有结论的问题：「What is the right long-term mechanism for extensibility: CustomOp, PluggableLayer or vLLM IR?」ProExpertProg 同一天提议为这个问题单开一份 RFC。两个月后 PR #63371 弃用了三个选项里的 vLLM IR。

头部这一路的选择怎样写，[《多实现的选择与回退》的「写在模型代码里」](/multiple-implementations-selection-and-fallback.html#1-写在模型代码里)举过例子：`vllm/models/minimax_m3/nvidia/sparse_attention_flashinfer.py` 开头的 `_IS_SM90 = current_platform.is_device_capability(90)`。这类选择不经过任何候选表，部署者不改代码换不掉，日志里也看不到；换来的是模型作者能直接读到这一步在这块卡上调的是哪个 kernel。

### 3. 主张：两轨共用 kernel 与契约，分开的只是谁来决定

> [!IMPORTANT] 主张五：分轨分的是决定权，不是算子库
> 两轨的区别应当只在「谁来决定用哪个实现」：头部模型由模型代码在调用点决定，长尾模型由选择点决定。两轨应当共用同一批 kernel（作为有名字、有 schema 的算子），以及第四章的同一份契约测试。头部模型可以不经过选择点，不可以不经过契约。反过来，共用的层不应当为某一个头部模型的特例加参数。

它针对的具体问题：

1. **头部模型的融合算子同样要和参考比**。第四章举过 `tests/models/qwen3_5/` 下把容忍度写成字面量的例子。v0.35.0 的 `tests/models/` 下已经有按模型分的测试目录，这些测试用的参考语义和容忍度应当来自和长尾一轨相同的契约；
2. **写给头部模型的 kernel，长尾一轨用得上**。amukho 2026-05-20 在 RFC #42770 下从 CPU 后端的角度问过，按模型存放 kernel 会不会造成重复，他们已经看到状态空间模型的 CPU kernel 在两个模型家族之间复用，建议是：「Instead of having per model per vendor kernels isn't it better to have per vendor ops/kernels which can then be invoked across multiple models/model families.」kernel 登记成有名字的算子，才能既被头部模型直接调用，又作为长尾一轨某个选择点的候选；
3. **共用的层不再跟着模型变体膨胀**。`FusedMoEFactory` 有 56 个参数，其中一批是为某一类模型加进来的，每个专家实现要么支持它们，要么在能力声明里拒绝（[《多实现的选择与回退》的「整层的 MoE：什么时候值得」](/multiple-implementations-selection-and-fallback.html#3-整层的-moe什么时候值得)）。有了头部一轨，这类特例应当留在那个模型自己的目录里。

### 4. 分轨的代价

- **每个模型、每种硬件一份代码**。v0.35.0 里 20 个模型已经有 37 个厂商子目录。ProExpertProg 2026-05-15 在 RFC #42770 下的意见：「Duplicated definitions will accumulate bugs independently, and maintenance costs will increase over time.」[同一个模型的修复要在几份代码里各改一次](/multiple-implementations-selection-and-fallback.html#1-写在模型代码里)；
- **头部模型里的选择不可配置、不可观测**，这是 RFC 有意接受的；
- **两轨的层正在分开**。主张里「共用同一批 kernel」能成立的层级是 PyTorch 算子（`torch.ops._C.*` 这一层），不是 `vllm/model_executor/layers/` 下的层：上一节说过，两头对层的要求相反，硬件无关的层已经另起一套；
- **头部模型还用不用共用的层，没有定论**。sheep94lion 2026-07-18 在 RFC #42770 下问：「Will future head models still be built upon RowParallelLinear/FusedMoE/... from model_executor or be totally self-contained under models/model_name/xxx?」这个问题到 issue 关闭时没有人回答。

## 八、总图与逐项对照

### 1. 三层的总图

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：按本文主张组织的算子层：两轨的模型定义、按绑的东西分的选择点、三样共用的底座（设计主张，不是 vLLM 现有结构）
flowchart TB
    subgraph TOP["上层：两轨的模型定义"]
        direction TB
        T1["<b>头部模型</b><br/>• 每家硬件一份模型代码<br/>• 在调用点直接调用融合算子"]
        T2["<b>长尾模型</b><br/>• 一份共用的模型定义<br/>• 只写层，不写平台判断"]
    end
    subgraph MID["中层：选择点，个数由绑的东西决定"]
        direction TB
        S1["<b>什么都不绑</b><br/>• 归一化、激活、RoPE<br/>• 构造层时选，或推迟到编译时"]
        S2["<b>绑持久布局</b><br/>• 线性层的 kernel、attention 后端、MoE 的专家实现<br/>• 构造或加载时选一次"]
        S3["<b>绑本步属性</b><br/>• all-reduce、通信与 GEMM 的重叠、采样<br/>• MoE 的分块参数、线性注意力与 SSM 的 decode kernel<br/>• 每次调用选"]
        S4["<b>绑图的形状</b><br/>• 融合 pass<br/>• 编译时选"]
        S5["<b>换整个类（与上面四格正交）</b><br/>• PluggableLayer 一类的整层替换<br/>• 层实例化时"]
        S1 ~~~ S2
        S2 ~~~ S3
        S3 ~~~ S4
        S4 ~~~ S5
    end
    K["<b>kernel 库</b><br/>• 每个 kernel 是一个有名字、有 schema 的算子<br/>• 两轨共用，名字不随交付方式变"]
    subgraph BASE["下层：三样统一的底座"]
        direction TB
        B1["<b>契约（第四章）</b><br/>• 参考语义、判定方式、测试入口<br/>• 登记的实现自动进入比对"]
        B2["<b>选择协议（第五章）</b><br/>• 能力声明、选择记录、覆盖入口的形状"]
        B3["<b>树外登记（第六章）</b><br/>• 加候选、换整个类、换整个模型"]
    end
    T2 -- "经过选择点" --> MID
    T1 -- "不经过选择点" --> K
    MID -- "选中的实现" --> K
    K -. "每个实现和同一份参考语义比对" .-> B1
    MID -. "每个选择点同一种声明、记录与覆盖" .-> B2
    MID -. "插件从这里加候选或换类" .-> B3
    classDef head fill:#fff3e0,stroke:#b45309
    classDef tail fill:#e3f2fd,stroke:#1565c0
    classDef base fill:#e8f5e9,stroke:#2e7d32
    class T1 head
    class T2,S1,S2,S3,S4,S5 tail
    class K,B1,B2,B3 base
```

**说明**：

- 中层的四格照[三张选择机制表](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)「绑什么」一列的口径，不是互斥的分类：MoE 层同时出现在第二格和第三格，因为它绑两样；融合 pass 把 all-reduce 的一部分选择提前到了编译期，所以 all-reduce 既在第三格，也和第四格有关；线性注意力与 SSM 的后端随层类型定，不需要选，它的 prefill kernel 和 decode kernel 共用一份状态，分别落在第二格的时间点和第三格；LoRA 的 wrapper 一个平台一种，编号表每步重建但不换 kernel，所以图里没有单独画它；
- 头部模型的那条边绕过了中层，所以也绕过了选择协议和树外登记这两样底座，但落到 kernel 库以后仍然受契约约束。这是主张五的图示；
- 图里没有画时间。各格的时间点见[《多实现的选择与回退》里按一次启动排开的那张图](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定)。

### 2. 现状与主张的逐项对照

| 项目 | v0.35.0 的现状 | 主张 | 主张的代价 |
|---|---|---|---|
| 选择点的个数与时间点 | 十四行，时间点由绑的东西决定；LoRA、线性注意力与 SSM、MoE、通信与 GEMM 的重叠各拆成两到三处 | 不变 | 无 |
| 什么都不绑的小算子 | `CustomOp` 与已弃用的 IR 并存，IR 计划迁回 `CustomOp` | 一个选择点，不另加改变调用路径的层 | 放弃编译时再选；开编译时仍然整类停用、走参考实现 |
| 参考语义 | 每类都有，分散在生产代码和测试工具里 | 每个算子一份，写在算子旁边 | 模型专属的融合算子也要交 |
| 容忍度 | IR 的 5 个算子有按数据类型的表，其余是测试文件里的字面量 | 默认表加逐算子的覆盖；判定方式可以是代码 | 改默认值影响一片 |
| 新实现进入比对 | IR 自动；MoE 加一行；attention 改名单；线性层、LoRA、线性注意力与 SSM 每个 kernel 自己写 | 登记了就进 | 每个选择点要能枚举自己的候选 |
| 能力声明 | 五种形式，两种带理由；线性注意力与 SSM 的检查写在层里，一套里混着三种 | 平台检查与请求检查分开，都带理由 | 每个候选补理由；热路径上理由要是常量 |
| 成功时的拒绝理由 | attention 与 MoE 在 debug 日志；线性层丢弃 | 进选择记录 | 一次性的选择改成全部求值 |
| 选中了谁 | 三项最重要的选择在 debug 级；结果散在五种对象上 | 每个选择点一条 INFO 摘要，明细在同一处 | 启动日志变长 |
| 每步的选择走了谁 | 不记录 | 按（选择点，输入分桶，候选）计数；CUDA Graph 下记每个捕获尺寸选了谁 | 热路径上多一次计数；没有先例 |
| 部署者的覆盖 | 分布在五个配置类、`additional_config` 和环境变量里；只有 IR 能写完整顺序 | 按选择点的名字给有序名单和禁用名单；名字校验 | 每步的选择点只开放禁用名单 |
| 树外登记 | 十三个入口，四种形式，覆盖面有缺口 | 加候选、换类、换模型三种 | 对外承诺更重；现有插件要迁移 |
| 交付方式 | 扩展库、JIT、pip 钉版本并存 | 不统一；名字与 schema 不随交付方式变 | 无 |
| 头部模型里的选择 | 写在模型代码里，不可配置、不可观测；通信与 GEMM 的重叠也写在这里，只留了环境变量做整体开关 | 不变 | RFC 已接受 |
| 头部模型的契约测试 | 各模型的测试目录里各写各的 | 和长尾一轨用同一份契约 | 谁来要求、谁来检查没有着落 |

Table: 现状与主张的逐项对照（现状一列为 vLLM v0.35.0 的事实，其余两列为本文的主张）

## 九、这套主张站不住的地方

> **这套主张最可能在哪里重蹈 vLLM IR 的覆辙，还有哪些问题它没有解决？[^q6]**

**1、选择协议本身就是一层新抽象。**

第三章从 IR 的弃用里得到两条限制：不改变调用路径，不引入中间表示和 pass。选择协议守住了这两条：模型代码调层、层调 kernel 的路径不变，协议只规定候选回答问题时返回什么、选择方把结果记到哪。

但这个区别没有看上去那么牢。要让九张线性层的表、九个 MoE oracle 和 attention 的选择器真的用同一种 `Verdict` 和同一种记录，最省事的做法是抽一个公共的选择循环，各处都调它。到这一步，它就是一段所有选择都要经过的公共代码，离「一层」只差一个名字。它会不会像 IR 那样长出自己的配置项、测试目录和 CI 步骤，本文给不出保证。BadrBasowid 在 RFC 讨论里说的也是这个方向：只要一个算子有多个实现而又想自动选，包装层就会重新长出来，「starts to look very similar to IROps」。

**2、协议管的选择点，可能正是在变少的那些。**

WoosukKwon 反对保留 IR 优先级参数的理由是：新模型里小算子不再单独执行，针对它们的开关只会让用户困惑。同样的话可以原样用在选择协议上。头部模型绕开选择点之后，协议覆盖的是长尾一轨；而长尾一轨的去向是 Transformers 建模后端加一套还只有两个层的硬件无关实现。为一条正在重建的路径设计统一协议，时机未必对。

《算子开发》讲的另几类算子也说明，需要在多个候选之间排序的选择点比第五章设想的少：

- LoRA 一个平台只有一种 wrapper，没有候选，协议对它只剩一条启动记录，而现在那条 info 日志 `Using PunicaWrapperGPU.` 已经做到；
- 线性注意力与 SSM 的后端由层类型一对一决定，没有优先级表，也没有能力检查，因为没有东西要比；
- 通信与 GEMM 的重叠写在模型的前向里，本来就在头部一轨。

协议能带来实际变化的，是线性层、attention、MoE 这几个真有候选表的选择点，以及 SSM 层里的几处 kernel 选择。主张三的收益比它的形式看上去要窄。

**3、头部模型的契约测试没有执行机制。**

主张五说头部模型不可以绕开契约，但没有说谁来挡。RFC #42770 给的目录结构里每个模型自带 `tests/`，意思是各模型各管各的；一个模型专属的融合算子不交参考语义，现在没有任何检查会失败。要让这条主张有约束力，得有一条准入规则（[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)讲的那一类关口），而上游把模型目录分开的目的之一，正是让各家可以不受公共规则牵制、快速迭代。

**4、迁移成本没有估算。**

本文没有数过把现有的能力声明、日志、覆盖入口改成统一形状要动多少文件，也没有估过树外插件的迁移量。能确定的只有量级不小：线性层九张表、MoE 九个 oracle、attention 在各平台上各一种写法，`--linear-backend`、`--attention-backend`、`--moe-backend`、`--gdn-prefill-backend`、`--mamba-backend` 这些已经发布的参数还受弃用政策约束，不能直接换掉。

**5、主张没有实现，也没有测量。**

第五章的选择记录、每步的计数、有序名单的覆盖入口，vLLM 里都没有，本文也没有写出来跑过。「最多 896 次 `can_implement`」是按候选数算的上限，耗时没有测过；每步计数在热路径上的开销没有数据。

**6、上游的实际选择指向另一个方向。**

从 2026-05 到 2026-12，上游做的三件事都在减少公共抽象，而不是整理它：RFC #42770 把融合和分派写回模型代码；PR #63371 开始拆 vLLM IR，尽管它在四个条件上得分最高，讨论里也不止一位参与者表示更愿意保留它；RFC #44219 的应对是另起一套隔离的层，而不是把两头的需求收进同一套机制。「长期的扩展机制该是哪一个」这个问题提出后没有形成结论，两份 RFC 的 issue 一个因长期无人回复被自动关闭，一个被标为 stale。

这说明社区对「再加一层」的耐心有限，愿意为它付的维护成本很低。本文的主张要在这样的环境里成立，只能是不新增机制、只在现有机制被修改时顺手对齐的那一种：下一个要改能力声明的地方用（能否，理由），下一条要加的选中日志打在 info 级，下一个要开的树外入口照 `register_linear_kernel` 的样子写。

## 十、本文小结

1. **现状里的差异分两类**。《多实现的选择与回退》的三张选择机制表共十七行，vLLM 占十四行，来自十一套机制，另有两套不选 kernel。必然的：做决定的时间点由实现绑了什么决定，并带出有没有兜底、能力检查拆不拆、候选要不要常驻、用日志还是计数观测四项差异；候选共用一份布局或状态时可以晚定、分步定（`RDNAHybridW4A16LinearKernel`、SSM 的 decode kernel）。偶然的：候选怎样登记、能力声明返回什么（五种形式，SSM 一套里混着三种）、覆盖入口放在哪（五个配置类、`additional_config` 加环境变量）、选中结果打在哪一级、成功时留不留拒绝理由、指定的实现不满足时告警退回还是报错。
2. **做决定的时间点不该统一**（主张一）。一套机制管不了三种时间点；同时绑两样的 MoE 层拆成两个选择点是如实的写法，LoRA、线性注意力与 SSM、通信与 GEMM 的重叠也是这样拆的。vLLM IR 只统一了什么都不绑的那一类，在四个条件上得分最高，仍因调用路径多一层、带进一批 pass、被选的算子不再单独出现而被弃用。
3. **契约应当跟着算子走**（主张二）。每类算子都已经有参考语义，但只有 IR 的 5 个算子把容忍度按数据类型写成了表，别处是测试文件里的字面量，头部模型的测试把同样的数又写了一遍。
4. **选择协议统一的是接口形状**（主张三）。候选带理由地声明能力，选择方返回一条包含拒绝理由的记录，记录进同一处，覆盖入口是按选择点命名的有序名单加禁用名单。各选择点仍在自己的时间点调用。每步的选择只计数。训练侧 TE 的 FP8 recipe 已经接近这个形状（平台给默认、调用方覆盖、每个 recipe 一个硬件检查、不兜底），但默认值有 TE 和 Megatron-LM 两个来源。
5. **树外登记收成三种**（主张四）。v0.35.0 有十三个入口、四种形式，线性层、MoE、线性注意力与 SSM 的 kernel、采样各有缺口；通信与 GEMM 的融合 kernel 写在头部模型的代码里，不在这条主张的范围内。往选择点加候选应当是同一个写法。交付方式不纳入统一，名字与 schema 不随交付方式变。
6. **分轨分的是决定权**（主张五）。头部模型在调用点直接决定，长尾模型经过选择点；两轨共用 kernel（PyTorch 算子这一层）和契约测试。v0.35.0 里 20 个模型已有 37 个厂商子目录。
7. **主张的弱点**：协议容易长成新的一层；它覆盖的长尾一轨正在重建，LoRA、线性注意力与 SSM 的后端、通信与 GEMM 的重叠这几类本来就没有候选表；头部模型的契约没有执行机制；迁移成本未估算；没有实现和测量；上游半年来的实际选择是减少公共抽象。

**对照清单**（设计一个引擎或一个硬件插件的算子层时逐条核对）：

1. 列出每个要选实现的地方，写下它绑了什么。绑两样的拆成两处。
2. 每一处的时间点和它绑的东西对得上吗？绑持久布局的有没有被放到每步，绑本步属性的有没有被提前到构造时。
3. 每个算子有没有一份能直接运行的参考语义，写在哪个文件。
4. 容忍度或判定方式是不是和参考语义写在一处，测试里有没有手抄的数。
5. 新登记一个实现，不改测试文件能不能进入和参考的比对。
6. 每个候选拒绝一个请求时，是不是返回了一条理由。
7. 一次性的选择成功以后，能不能在默认日志级别下查到选了谁、排在它前面的为什么没选上。
8. 每步的选择有没有计数；开了 CUDA Graph 时，每个捕获尺寸选了谁有没有记录。
9. 部署者换实现的入口是不是同一种写法，写错名字会不会报错。
10. 树外插件往每个选择点加候选的写法是不是同一个，有没有哪个选择点进不去。

## 十一、自测

1. 低比特线性层全被拒时抛 `ValueError`，all-reduce 的候选都不接时落到 pynccl。这个差异是必然的还是偶然的？

   <details markdown="1"><summary>答案</summary>
   必然的。线性层绑权重的持久布局，一个什么都能做的兜底意味着解量化再乘，`qkv_proj` 一次 decode 调用的权重访存下限约为原生 kernel 的 8.8 倍，所以在启动时报错；all-reduce 绑本步的消息大小，各实现读写同一个普通张量，退到 pynccl 不用改任何状态。
   </details>

2. 线性层的 `can_implement` 返回（能否，理由），attention 的 `validate_configuration` 返回理由的列表，all-reduce 的 `should_*` 返回布尔值。这三者的差异里，哪一部分有理由？

   <details markdown="1"><summary>答案</summary>
   有理由的只有一部分：all-reduce 的检查在每次调用的热路径上，所以拆成启动时的 `disabled` 和每次调用的 `should_*`，后者只读元信息。返回值带不带理由、用二元组还是列表装，没有理由：线性层和 attention 都是构造时选一次，时间点相同，返回类型不同。
   </details>

3. vLLM IR 在四个评判条件上满足得最多。按上游的原话，它被弃用的直接理由是什么？这能不能证明「做决定的时间点不该统一」？

   <details markdown="1"><summary>答案</summary>
   RFC #42770 的理由是积累的抽象和编译 pass 让代码不透明、难优化，有了写进模型代码的手工融合之后没有理由继续发展这一层；WoosukKwon 2026-05-28 补充，新模型里 RMSNorm 和 RoPE 都融进了别的算子、几乎不单独执行，融合的组合又一直在变，难以标准化。不能证明：IR 只统一了什么都不绑的那一类，没有尝试统一时间点。时间点不该统一的依据是绑的东西对时间点的硬约束。
   </details>

4. 主张二要求每个算子的参考语义写在算子旁边。这是不是要求每个选择点的表尾都放一个参考实现作兜底？

   <details markdown="1"><summary>答案</summary>
   不是。参考语义只承担测试基准的角色。绑持久布局的选择点没有兜底是有理由的；attention 的参考实现需要连续的历史 K、V，放不进分页的 KV cache，本来也当不了运行时的候选。
   </details>

5. 按主张三，开了 CUDA Graph 的 decode 路径上，all-reduce「某一步走了哪个实现」应当怎样记录？为什么不用每步计数？

   <details markdown="1"><summary>答案</summary>
   记每个捕获尺寸选了谁，作为一次性的记录走日志。all-reduce 的判断链在模型的 `forward` 里面，CUDA Graph 重放时不执行 Python，判断只在捕获每张图时执行一次，计数器数到的是捕获次数，不是执行次数。
   </details>

6. 头部模型在模型代码里直接调用融合 kernel。按主张五，它绕开了三样底座里的哪两样，没有绕开哪一样？v0.35.0 里有什么迹象说明没有绕开的那一样还没有落实？

   <details markdown="1"><summary>答案</summary>
   绕开了选择协议和树外登记，没有绕开契约。迹象：`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 把 `atol` 1e-3、`rtol` 1e-3（fp16）或 1.6e-2（bf16）写成字面量，数值和 `vllm/ir/tolerances.py` 默认表里对应的两行相同，却没有引用那张表；那张表在 v0.35.0 里只被 `vllm/ir/op.py` 直接引用。
   </details>

7. LoRA 每步重建编号表，GDN 层在混合 batch 里每步选 decode kernel。按主张三的「每步的选择只计数」，两者都要按（选择点，输入分桶，候选）计数吗？

   <details markdown="1"><summary>答案</summary>
   只有 GDN 的 decode kernel 要。它每步在 packed decode、`fused_sigmoid_gating_delta_rule_update`、带草稿 token 的 CUDA kernel 之间选，几个 kernel 读写同一份状态槽位，是在候选之间选；混合 batch 不整图回放，选择每步真的执行，计数数到的是执行次数。LoRA 的编号表换的是数据，kernel 在一个平台上只有一种，不是选择点；要记的只有启动时选了哪个 wrapper，那条 info 日志已经有了。
   </details>

## 十二、附录：十一套选择机制的写法

每一格的出处是[三张选择机制表](/multiple-implementations-selection-and-fallback.html#5-各套机制一览)、[「候选登记在哪，部署者能改什么」](/multiple-implementations-selection-and-fallback.html#3-候选登记在哪部署者能改什么)、[「哪四条」](/multiple-implementations-selection-and-fallback.html#1-哪四条)和[「各套机制做到了几条」](/multiple-implementations-selection-and-fallback.html#2-各套机制做到了几条)四张表，以及《算子开发》讲这一类算子的那一篇（[《LoRA》的「v0.35.0 里的选择点」](/lora-operators.html#2-v0350-里的选择点)、[《线性注意力与 SSM》的「两层选择」](/linear-attention-and-ssm-operators.html#1-两层选择层类定后端层里再选-kernel)、[《通信算子》的「打开，以及接一种新的融合 kernel」](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel)、[《采样算子》的「每步怎样选中它」](/sampling-operators.html#4-每步怎样选中它)等）。

| 机制 | 候选怎样登记 | 能力声明的形式 | 部署者的覆盖入口 | 选中了谁，在哪一级日志 |
|---|---|---|---|---|
| `CustomOp` | 层类上的 `forward_*` 方法 | 没有：看类里有没有这个平台的方法 | `CompilationConfig` 的 `custom_ops` | debug |
| vLLM IR（已弃用） | `register_impl` 登记在算子名下 | `supported` 是一个布尔值<br/>`supports_args` 是返回布尔值的函数<br/>都不带理由 | `--ir-op-priority`，可写完整顺序 | info：最终的优先级表 |
| 低比特线性层 | 源码里的九张列表 | `is_supported` 与 `can_implement`，各返回（能否，理由） | `--linear-backend` 过滤<br/>环境变量 `VLLM_DISABLED_KERNELS` 删候选 | debug，每种 kernel 一行，不带层名 |
| LoRA | 没有表：平台类的 `get_punica_wrapper()` 返回一个 wrapper 的全限定名 | 没有：一个平台一种实现 | 只在 XPU 上有：环境变量 `XPU_USE_TRITON_KERNEL=1` 或 `VLLM_BATCH_INVARIANT=1` 改用 GPU 的 wrapper | info：`Using PunicaWrapperGPU.`；分块配置的来源是 info 或 warning |
| attention 后端 | `AttentionBackendEnum` 的成员 | `validate_configuration`，返回理由的列表，空表示合格 | `--attention-backend`，只能指定一个 | debug |
| 线性注意力与 SSM | 后端：`MambaAttentionBackendEnum`，与层类的 `mamba_type` 一对一<br/>kernel：写在层的构造函数里 | 后端：没有，只在开了 `VLLM_BATCH_INVARIANT` 时查一次<br/>GDN prefill：`_resolve_gdn_prefill_backend` 只返回选中的名字<br/>带草稿 token 的 GDN decode：`_fused_gdn_decode_unsupported_reason` 返回一条理由或 `None`<br/>Mamba2：`MambaConfig.validate_prefill_backend` 不满足就抛 `ValueError` | 后端：没有入口<br/>`--gdn-prefill-backend`，存进 `VllmConfig.additional_config`<br/>`--mamba-backend`、`--mamba-prefill-backend`，在 `MambaConfig` 里<br/>decode 侧只有环境变量 `VLLM_GDN_DECODE_KERNEL`、`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | info：GDN prefill、Mamba2 单步各一行；某一步走了哪个 decode kernel 不记录 |
| MoE 层 | `fused_moe/oracle/` 下九个文件里的枚举与排表函数（[oracle](# "tip: vLLM 的 MoE 层里按量化格式分的选择函数：排出候选顺序，逐个问专家类能不能做，返回第一个答应的。")） | `is_supported_config`，返回（能否，理由） | `--moe-backend`，只能指定一个<br/>环境变量 `VLLM_TUNED_CONFIG_FOLDER` 换调优文件 | debug；info 级只有通信段的类名 |
| all-reduce | `CudaCommunicator.__init__` 里逐个构造 | 属性 `disabled`<br/>方法 `should_*`，返回布尔值 | 一组环境变量<br/>`disable_custom_all_reduce` | info：可用的候选列表；某一次走了谁不记录 |
| 通信与 GEMM 的重叠 | 没有表：模型的前向里在融合 kernel 与「GEMM + `sp_reduce_scatter`」之间二选一 | `maybe_init_gemm_rs_ar`、`can_run`、`should_run` 都返回布尔值；启动时不能用的理由只在 warning 里 | 环境变量 `VLLM_ENABLE_GEMM_RS`（默认关）、`VLLM_KIMI_K3_GEMM_AR`，只能整体开关 | info：`GEMM-RS is enabled.`；某一次融没融不记录 |
| 采样 | 没有表：model runner 里 `Sampler` 与 `RejectionSampler` 二选一，`Sampler.sample` 里再分两条路 | 调用方统一判断：`GPUModelRunner.sample` 看有没有草稿 token，`fused_sampler_eligible` 看四个排除条件 | 环境变量 `VLLM_USE_FLASHINFER_SAMPLER`<br/>走不走拒绝采样不能覆盖，`rejection_sample_method` 只选验证方法 | info 或 warning：启动探测；某一步走了哪条不记录 |
| 融合 pass | `PassConfig` 的开关决定加入哪些 pass | 模式能否匹配<br/>`is_applicable_for_range` | `--compilation-config` 里的 `pass_config` | debug：每个 pass 匹配了多少处 |

Table: 十一套选择机制在四件事上的写法（vLLM v0.35.0）

[^q0]: 分两类。必然的差异是做决定的时间点：绑持久布局的（低比特线性层的 kernel、attention 后端、MoE 的专家实现）最晚在构造或加载时定且只定一次，线性注意力与 SSM 的后端随层类型定，绑本步属性的（all-reduce、通信与 GEMM 的重叠、采样、MoE 的分块参数、LoRA 的编号表、SSM 的 decode kernel）最早到调用时才能定，绑图的形状的融合 pass 在编译时定，什么都不绑的（`CustomOp`、vLLM IR、LoRA 的 wrapper）任选；由时间点带出的四项差异也有理由：有没有兜底、能力检查拆不拆开、没选中的候选要不要常驻、用日志还是计数观测。偶然的差异是同一件事的不同写法：候选怎样登记，能力声明的五种形式（SSM 一套里还混着三种），覆盖入口分布在五个配置类、`additional_config` 和环境变量里，三项最重要的选择结果都在 debug 级而一个平台只有一种实现的 LoRA 在 info 级，线性层成功时丢弃拒绝理由而 attention 保留，GDN 指定的 kernel 不满足时告警退回而 Mamba2 报错。详见[第二章](#二现状里的差异必然的与偶然的)。

[^q1]: 本文的主张是一样不统一、三样统一。不统一做决定的时间点：选择点的个数由绑的东西决定，同时绑两样的拆成两处（[第三章](#三不该统一的做决定的时间点)）。统一三样底座：契约（每个算子一份参考语义和判定方式，登记的实现自动进入比对，[第四章](#四该统一的底座之一契约)）；选择协议（候选带理由地声明能力，选择方返回含拒绝理由的记录并记到同一处，覆盖入口是按选择点命名的有序名单加禁用名单，[第五章](#五该统一的底座之二选择协议)）；树外登记（加候选、换整个类、换整个模型三种扩展点，[第六章](#六该统一的底座之三树外登记)）。交付方式不统一。头部模型可以绕开选择点，但和长尾模型共用 kernel 与契约测试（[第七章](#七头部模型与长尾模型分轨)）。这些是设计主张，vLLM v0.35.0 里没有实现，弱点见[第九章](#九这套主张站不住的地方)。

[^q2]: 有理由的是时间点和它带出的四项后果：绑持久布局的三套没有兜底，是因为通用布局慢（解量化兜底的权重访存约为原生 kernel 的 8.8 倍）；all-reduce 把能力检查拆成启动时和每次调用两半，是因为检查在热路径上；每步才定的候选要常驻，是因为启动时不知道之后的输入；每步的选择不能靠日志观测。没有理由的是：能力声明有五种形式（二元组、理由列表、布尔值、调用方判断、没有声明），线性注意力与 SSM 把检查写在层里、一套里混着三种；覆盖入口分在 `KernelConfig`、`AttentionConfig`、`MambaConfig`、`CompilationConfig`、`ParallelConfig` 五个配置类、`VllmConfig.additional_config` 和环境变量里，能写完整顺序的只有已弃用的 IR；线性层、attention、MoE 专家实现的选中结果都在 debug 级，LoRA 的 wrapper、GDN prefill 的 kernel 却在 info 级；同是构造时选一次，线性层成功时丢弃拒绝理由，attention 把它们打在 debug 日志里；同是共用状态、有 Triton 兜底的 SSM kernel，GDN 指定的不满足时告警退回，Mamba2 报错。详见[第二章](#二现状里的差异必然的与偶然的)。

[^q3]: vLLM IR 给每个算子一份原语写的参考实现，让各家实现登记在算子名下并声明能力，用一张按平台给默认值、部署者可写完整顺序的优先级表来选，开编译时可以推迟到图上再选；登记的实现自动进入测试比对。代价是调用路径多一层（一次 RMSNorm 调用经过 `CustomOp`、IR、PyTorch Dispatcher 三层选择）、多出三个 IR 自己的 pass 文件、8 个融合 pass 文件的模式和编译缓存键都依赖它，而从 v0.28.0 到 v0.35.0 只从 2 个算子迁到 5 个。上游的理由在 RFC #42770：抽象和编译 pass 让代码不透明、难优化；融合写进模型代码之后，被选的小算子在新模型里几乎不再单独执行，融合的组合又一直在变。详见[第三章](#三不该统一的做决定的时间点)。

[^q4]: 四个环节的形状。① 候选声明能力：平台检查与请求检查分开，不合格必须带理由；② 选择方返回一条选择记录：选中的候选、排在它前面的每个候选和理由、部署者的哪项配置改变了结果；③ 记录的去处：一次性的选择在启动时每个选择点一条 INFO 摘要、明细可查，每步的选择按（选择点，输入分桶，候选）计数；④ 覆盖入口：按选择点的名字给有序名单和禁用名单，名字校验。不统一的是什么时候选、请求里装什么、全被拒时怎么办。这是主张，v0.35.0 里只有各个零件的先例。详见[第五章](#五该统一的底座之二选择协议)。

[^q5]: 按本文的主张，还要共用两样：kernel（作为有名字、有 schema 的 PyTorch 算子，头部模型直接调用，长尾模型把它当作选择点的候选）和契约测试（参考语义与判定方式）。分开的是谁来决定用哪个实现：头部模型由模型代码在调用点决定，长尾模型由选择点决定。事实一侧，v0.35.0 里按硬件分开的模型目录仍然取用 `vllm/model_executor/layers/` 下共用的层，但两头对这些层的要求相反（一头想放弃可编译，一头依赖编译），上游已经另起一套硬件无关的层，所以能稳定共用的层级是 PyTorch 算子，不是层。详见[第七章](#七头部模型与长尾模型分轨)。

[^q6]: 最可能重蹈覆辙的是选择协议：它不改变调用路径、不引入中间表示和 pass，但落地时最省事的做法是抽一个公共的选择循环，那就成了所有选择都要经过的一段公共代码。没有解决的问题有五个：协议覆盖的长尾一轨正在重建，被选的小算子在新模型里越来越少单独出现，LoRA、线性注意力与 SSM 的后端、通信与 GEMM 的重叠这几类本来就没有候选表，协议真正改变的只有线性层、attention、MoE 和 SSM 层里的几处 kernel 选择；头部模型的契约测试没有执行机制；迁移成本没有估算；主张没有实现和测量；上游从 2026-05 到 2026-12 的实际选择（融合写回模型代码、拆 vLLM IR、另起隔离的层）都在减少公共抽象。详见[第九章](#九这套主张站不住的地方)。
