---
layout: post
series: operator-engineering
title: "算子工程（12）：一个理想的算子选择层——该统一什么、该分开什么"
subtitle: "An Ideal Operator Selection Layer: What to Unify and What to Keep Apart"
tags: [Operator, Kernel, vLLM, Architecture, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-09-13
---

> **更新 @2026-12-31**：本文讨论的现状以 vLLM v0.35.0（2026-12-08 发布）为准，事实取自《算子开发》系列各篇。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

同一件事，vLLM 里有十来种写法：线性层从一张候选表里逐个问，attention 看优先级列表，all-reduce 每次按消息大小现判，采样写在 `if` 里。它们都在回答「这一次用哪个实现」，怎样登记、怎样改、怎样查却各不相同。

[《算子开发》](/operator-development-from-kernel-to-engine.html)系列一类一类地讲过这些写法，[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html)把它们放在一起比较，得出了评判一个选择层的四个条件。这一篇往下走一步：如果从零组织一个覆盖全部算子的算子层，哪些东西该做成一套，哪些该分开。

**本文是设计讨论，不是源码分析。**文中有两种句子：

1. **事实**：vLLM v0.35.0 的源码、上游的 [RFC](# "tip: Request for Comments，开源项目里征求意见的设计提案。vLLM 的 RFC 以 GitHub issue 的形式发布。") 和 PR 里能核对的内容。每一条都带出处：指向《算子开发》对应小节的链接，或者上游的 issue、PR；
2. **主张**：本文作者的设计意见。写在标着「主张」的提示块里，或者用「应当」「建议」这类措辞。主张描述的东西 vLLM 里没有；本文只在第九章用一个 CPU 脚本跑过简化的版本。

贯穿的例子沿用[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#二一次选择)的那一个：[H100](# "tip: NVIDIA Hopper 架构的数据中心 GPU，compute capability 为 9.0。") 上服务 Llama 3 8B 的 [GPTQ](# "tip: 一种训练后量化方法：逐层求解，把权重量化到 4 bit 或 8 bit。") 4 bit 量化版本（权重 4 bit、激活 16 bit，写作 W4A16），每层的 `qkv_proj` 要从 CUDA 的七个候选里选一个矩阵乘 kernel。本文的核心问题是：

> **vLLM v0.35.0 里选实现的机制有十来套，它们之间的差异，哪些是算子本身决定的，哪些只是各写各的？[^q0] 从零设计一个覆盖全部算子的算子层，该统一什么、该分开什么？[^q1]**

## 一、总览

本系列前面三篇讲到选择时，各留下一个没有回答的问题。本篇接着回答：

| 来自哪一篇 | 留下的问题 | 本篇怎样回答 |
|---|---|---|
| [《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html#13-同一个算子可能有两套容忍度) | 参考实现和容忍度散在各个测试文件里，同一个算子能有两套，新实现该和哪一套比 | 每个算子一份契约，写在算子旁边（[第四章](#四该统一的底座之一契约)） |
| [《算子的准入与生命周期》](/operator-admission-and-lifecycle.html) | 一个实现能不能进默认、能不能删，要先知道谁在用它，而现在查不全；vLLM IR 是怎样拆的讲了，为什么要拆没有讲 | 每次选择留一条记录（[第五章](#五该统一的底座之二选择协议)）；IR 被撤的理由（[第三章](#三ir-为什么被撤)） |
| [《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html#3-llama-用到的四个扩展点) | 插件要面对的入口形状各异，登记成功了也不一定用得上 | 登记收成三种形状，登记时写明位置（[第六章](#六该统一的底座之三树外登记)） |

Table: 前面三篇留下的问题与本篇的回答

回答分四步：

1. **现状**（第二、三章）：现有的差异分成有理由的和没有理由的两类；曾经有过的一次统一（vLLM IR）为什么被撤；
2. **主张**（第二章末尾、第四到八章）：做决定的时间点不统一；契约、选择协议、树外登记三项统一；模型代码按硬件分开之后，这三项怎样共用；第八章汇成一张总图和一张对照表；
3. **例子**（第九章）：把低比特线性层的那张候选表按主张改一遍，改造前后都跑出来对照；
4. **弱点与落地**（第十、十一章）：主张站不住的地方，以及真要做的话第一步改哪几处。

文中把用量最大、值得按硬件各写一份代码的少数模型叫**头部模型**，其余的叫**长尾模型**。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：从现状里的两类差异和一次被撤的统一，到三项底座的主张，再到一个改完的例子和落地第一步
flowchart TB
    subgraph GF["现状：哪些差异有理由，统一过一次的结果怎样"]
        direction TB
        C2["<b>必然的与偶然的差异（第二章）</b><br/>• 必然的：绑的东西不同，能做决定的时间点就不同<br/>• 偶然的：能力声明、覆盖入口、日志各写各的<br/>• 主张一：时间点不统一"]
        C3["<b>IR 为什么被撤（第三章）</b><br/>• 换来的：登记了就进比对，部署者能排顺序<br/>• 付出的：调用多一层，9 个融合文件跟着它写<br/>• 留下两条限制：不改调用路径，不加新的 pass"]
        C2 -- "时间点不能合并，那只把一类算子收成一套呢" --> C3
    end
    subgraph GC["主张：三项底座该统一"]
        direction TB
        C456["<b>三项底座（第四～六章）</b><br/>• 契约：参考语义、判定方式、自动比对<br/>• 选择协议：能力声明、选择记录、覆盖入口<br/>• 树外登记：三种扩展点，登记时写明位置"]
        C7["<b>头部模型与长尾模型分轨（第七章）</b><br/>• 头部模型按硬件各写一份，直接调用融合算子<br/>• 长尾模型走共用的定义和选择点<br/>• 两轨共用 kernel 与契约"]
        C8["<b>总图与逐项对照（第八章）</b><br/>• 三层的总图<br/>• 现状、主张、代价三列对照"]
        C456 -- "模型定义分开以后，底座谁在用" --> C7
        C7 -- "放进一张图" --> C8
    end
    subgraph GR["检验：改一个点，再找弱点"]
        direction TB
        C9["<b>一个选择点按主张改完（第九章）</b><br/>• 线性层的候选表，改造前后各跑一遍<br/>• 查理由、排顺序、插件的位置、抓出算错的实现"]
        C10["<b>这套主张站不住的地方（第十章）</b><br/>• 协议本身是一层新抽象<br/>• 头部模型的契约没人把关<br/>• 上游的实际选择"]
        C11["<b>落地第一步（第十一章）</b><br/>• 三处小改动，都落在上游已经开着的 issue 上"]
        C9 -- "脚本跑通不等于上游能用" --> C10
        C10 -- "避开弱点，能先做什么" --> C11
    end
    C3 -- "守住两条限制，还剩什么可以统一" --> C456
    C8 -- "照它改一张真实的表" --> C9
    classDef fact fill:#e3f2fd,stroke:#1565c0
    classDef claim fill:#fff3e0,stroke:#b45309
    classDef review fill:#e8f5e9,stroke:#2e7d32
    class C2,C3 fact
    class C456,C7,C8 claim
    class C9,C10,C11 review
```

**说明**：

- **现状**：时间点的差异和它带来的几项后果，由算子绑的东西决定；能力声明的形式、覆盖入口、日志级别的差异没有这样的理由（[第二章](#二现状里的差异必然的与偶然的)）。只把不绑东西的小算子收成一套，vLLM 试过，结果是弃用（[第三章](#三ir-为什么被撤)）；
- **主张**：[契约](#四该统一的底座之一契约)、[选择协议](#五该统一的底座之二选择协议)、[树外登记](#六该统一的底座之三树外登记)三项统一；[分轨](#七头部模型与长尾模型分轨)以后头部模型可以绕开选择点，不能绕开契约；[第八章](#八总图与逐项对照)汇总；
- **检验**：[第九章](#九一个选择点按主张改完)的例子能在 CPU 上跑；[第十章](#十这套主张站不住的地方)列反对意见；[第十一章](#十一落地第一步)挑出其中能先做的。

| 章 | 主题 | 内容 | 性质 |
|---|---|---|---|
| 二 | 必然的差异与偶然的差异 | 十一套机制<br/>绑的东西决定时间点，以及四项后果<br/>同一件事的不同写法<br/>时间点不该统一 | 事实，末尾一条主张 |
| 三 | IR 为什么被撤 | 它换来了什么、付出了什么<br/>上游的理由<br/>说明了什么 | 事实，末尾两条推论 |
| 四 | 契约 | 参考语义与容忍度现在写在哪<br/>主张与 `qkv_proj` 的一份契约<br/>代价与阻力 | 事实加主张 |
| 五 | 选择协议 | `qkv_proj` 的一次选择留下了什么<br/>协议的四个环节<br/>每步才定的选择点<br/>代价与阻力 | 事实加主张 |
| 六 | 树外登记 | 插件面对的入口<br/>硬件厂商在 RFC 里的意见<br/>三种扩展点<br/>交付方式不纳入统一 | 事实加主张 |
| 七 | 头部模型与长尾模型分轨 | 两份 RFC<br/>v0.35.0 里的三种模型定义<br/>两轨共用什么<br/>分轨的代价 | 事实加主张 |
| 八 | 总图与逐项对照 | 三层的总图<br/>现状与主张的对照表 | 主张 |
| 九 | 一个选择点按主张改完 | 改造前后的代码<br/>四件事各跑一遍 | 主张的示例，可运行 |
| 十 | 这套主张站不住的地方 | 六条反对意见与未解决的问题 | 对主张的反驳 |
| 十一 | 落地第一步 | 三处小改动，落在哪个 issue 上 | 主张 |
| 十二 | 本文小结 | 含一份对照清单 |  |
| 十三 | 自测 | 8 道题 |  |
| 十四 | 附录 | 十一套机制、绑的东西、插件入口、契约现状、零件、壳六张清单 | 事实 |

Table: 本文的章节安排

## 二、现状里的差异：必然的与偶然的

> **读 vLLM 源码的人觉得选择机制乱，这些差异里哪些有理由、哪些没有？[^q2]**

### 1. 十一套机制

vLLM v0.35.0 里选 kernel 或实现的机制有十一套：

- **小算子**：`CustomOp`，vLLM IR 的优先级表（已弃用）；
- **线性层与 LoRA**：低比特线性层的候选表，LoRA 的 `PunicaWrapper`；
- **按状态和权重分的大块**：attention 后端，线性注意力与 SSM，MoE 层；
- **通信**：all-reduce，通信与 GEMM 的重叠；
- **其余**：采样，编译期的[融合 pass](# "tip: 编译时在计算图上找到一段固定的算子模式，换成一个手写的融合 kernel 的图变换。")。

LoRA、线性注意力与 SSM、MoE 各绑两种东西，分两个时间点定，所以十一套机制对应十四个选择点。逐个的结果存在哪、什么时候定，见[《多实现的选择与回退》的附录](/multiple-implementations-selection-and-fallback.html#1-按机制查)。另有两项和它们正交：`PluggableLayer` 换整个层的类，按硬件分开的模型目录换整个模型。

十四个选择点都要回答同样的问题：候选在哪登记、谁声明能力、部署者怎样覆盖、选不到时怎么办、结果怎样观测，再加上绑什么、什么时候定。答案几乎没有两个完全相同。下面把这些不同分成两类。

### 2. 必然的差异：绑的东西决定时间点

#### 2.1 时间点由绑的东西定死

一个实现**绑**了什么，指它正确运行所依赖的、自己之外的东西（[「绑了什么，决定什么时候能定」](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定)）。它定死了能做决定的时间点：

![八个选择点各能在哪一刻定](/img/in-post/an-ideal-operator-selection-layer-bind-time.svg)

**说明**：

- 「太早」指决定要用的输入那时还不存在。启动时不知道下一步有 5 个 token 还是 300 个，也就不知道 all-reduce 的消息有多大；
- 「太晚」指依赖它的东西已经建好。换线性层的 kernel 要重排全部权重，Llama 3 8B 的 4 bit 线性层权重约 3.5 GB，不能每步做一次；不重排直接换，读出来的数是错的，也不报错（那一篇有[两种排法读错的例子](/multiple-implementations-selection-and-fallback.html#1-绑了什么决定什么时候能定)）。all-reduce 的几个实现读写同一个普通张量，这一步用一个、下一步用另一个，结果都对；
- MoE 占两行，因为它绑两种东西：专家权重的布局在构造时定，本步的 token 数到调用时才知道。

十四个选择点各绑什么、为什么挪不动，见[附录](#2-绑的东西与做决定的时间点)。

#### 2.2 能不能晚定，看候选之间的布局

看的是候选之间布局是否相同，不是算子属于哪一类。有两个反过来的例子：

- ROCm 上的 `RDNAHybridW4A16LinearKernel` 是低比特线性层里唯一能在运行中切换 kernel 的例子，因为它的两个 kernel 读同一份缓冲区；
- 线性注意力与 SSM 层的递推状态每步原地覆盖，prefill 和 decode 的几个 kernel 读写同一份状态槽位，所以 prefill 的 kernel 在构造时定，decode 的 kernel 能每步按 batch 的组成换（[「候选 kernel 共用一份布局，就能随时换」](/multiple-implementations-selection-and-fallback.html#2-候选-kernel-共用一份布局就能随时换)）。

LoRA 是另一种情形：每步变的是数据，不是实现。adapter 的 A、B 拷进启动时就分配好的槽位，编号表告诉 kernel 每个 token 用哪个槽位，kernel 不换。

#### 2.3 时间点带出的四项差异

时间点不同，还会带出四项同样有理由的差异：

1. **有没有必定成功的兜底**。[有兜底的那几套](/multiple-implementations-selection-and-fallback.html#1-按机制查)，参考实现和首选实现读写同样的数据，换过去不用动别的东西。绑持久布局的三套都没有兜底：什么都能做的实现意味着一种通用但慢的布局，例如给 W4A16 加解量化兜底，`qkv_proj` 一次 decode 调用要读的权重约为原生 kernel 的 8.8 倍（[「兜底有多贵」](/multiple-implementations-selection-and-fallback.html#4-兜底有多贵)）；
2. **能力检查要不要拆开**。每次调用才定的选择点，检查在热路径上，越少越好。所以 all-reduce 把探测硬件放在启动时，每次调用只剩几次比较；通信与 GEMM 的重叠拆成启动、构造、每次调用三级，最后一级只看 token 数。构造时只选一次的 MoE 专家实现没有这个压力，全部检查写在一起；
3. **没被选中的候选要不要常驻**。每步才定的选择点在启动时不知道之后会遇到多大的消息，每个候选的缓冲区都要建好（[《通信算子——all-reduce 及其与计算的重叠》的「每次才选要付的代价」](/communication-operators-all-reduce-and-overlap.html#4-每次才选要付的代价)）。`GemmRsAr` 的 `partial` 也是这样，开了就按最大 token 数占着；
4. **结果用什么方式观测**。一次性的选择可以打日志；每步的选择不能每步打日志，开了 [CUDA Graph](# "tip: CUDA 的一种执行方式：把一串 kernel 启动录下来，之后一次提交整串重放。重放时不执行 Python，所以图内的 Python 判断只在捕获时执行一次。") 时图内的判断只在捕获时执行。

### 3. 偶然的差异：同一件事的不同写法

除掉上一节，剩下的差异是同一件事在各处的不同写法。下图把十一套机制按时间点分组。「构造时」那一组六套机制都是启动时选一次，三列的写法却各不相同，这些不同没有理由。

![十一套选择机制在三件事上的写法](/img/in-post/an-ideal-operator-selection-layer-eleven.svg)

| 同一件事 | 有几种写法 | 差别最明显的例子 |
|---|---|---|
| 候选回答能不能做 | 五种，另有一套混着三种 | 线性层返回（能否，理由），attention 返回理由列表，IR 只返回布尔值 |
| 部署者怎样改 | 分布在五个配置类、一个字典和环境变量里 | 线性层的表[只能删、不能排](/multiple-implementations-selection-and-fallback.html#1-按机制查)：没有办法让 Marlin 排在 Machete 前面而又保留 Machete 作后备 |
| 选中了谁，记在哪 | 进汇总表、单独打一行、只在 debug、不记录 | 线性层、attention、MoE 专家实现进同一张 info 级的汇总表；LoRA、GDN prefill 各打各的一行 info；`CustomOp` 只有 debug |
| 选成功时，前面的为什么没选上 | 丢弃、一次列全、逐条记 | 线性层丢弃；attention 在 debug 日志里列出每个被拒后端的理由；MoE 每拒绝一个记一条 debug |
| 全被拒或指定的做不了时 | 带理由报错、不带理由报错、告警退回 | 线性层和 attention 抛 `ValueError`，附每个候选的理由；MoE 多数抛 `NotImplementedError`，不带理由。GDN 告警、退回 Triton，同类的 Mamba2 直接抛错 |

Table: 没有理由的五处差异（vLLM v0.35.0）

逐套机制的类名、参数名和五种能力声明各是哪几套，见[附录](#1-十一套机制的写法)。

### 4. 并存的几套壳

还有一种重复不在选择机制之间，而在它们外面：「把一个层接到各平台的实现上」这件事，v0.35.0 里有四套基类或机制在做，`CustomOp`、vLLM IR、`PluggableLayer`，以及 `vllm/model_executor/hw_agnostic/` 下另一个也叫 `CustomOp` 的基类。数量和状态见[附录](#6-把层接到各平台实现上的四套壳)。

IR 正在拆，属于过渡；第四套是有意的隔离，[RFC #44219](https://github.com/vllm-project/vllm/issues/44219) 要求硬件无关的模型定义不影响硬件专属的模型定义。代价落在[树外](# "tip: out-of-tree，简称 OOT，指不在 vLLM 主仓库里、以插件形式提供的硬件平台，例如昇腾的 vllm-ascend、Intel Gaudi 的 vllm-gaudi。")插件上：两张注册表都用类名作键，互不相通，插件给树内的 `RMSNorm` 登记的替换类，在硬件无关的路径上不会被用到，只打一条警告。

### 5. 一套机制管不了三种时间点

偶然的差异可以统一，必然的不行。设想把十四个选择点合成一套机制，它要在某个时间点做决定：

- 定在构造时，all-reduce、采样和通信与 GEMM 的重叠进不来，它们要的输入那时还不存在；
- 定在每次调用时，线性层和 attention 进不来，它们选中之后改写的权重和 KV cache 不能每步重排；
- 让这套机制「分阶段」，每个阶段处理一类，那它就是几个选择点共用一个名字。

MoE 层是第三种情况的现成例子。它既绑专家权重的布局，又绑本步的 token 数，v0.35.0 把它[拆成两次定](/multiple-implementations-selection-and-fallback.html#3-一次启动里的先后)：构造时由 oracle 选专家实现，每步由 `try_get_optimal_moe_config` 查分块参数。两次决定的输入、候选和覆盖方式都不同，写成两处是如实反映了它绑了两种东西。v0.35.0 里这样拆开的不止 MoE：

- LoRA 构造时按平台定 `PunicaWrapper`，每步重建编号表；
- 线性注意力与 SSM 构造层时按层类型定后端、定 prefill kernel，每步按 batch 的组成选 decode kernel；
- 通信与 GEMM 的重叠在启动时定能不能用、走哪种模式，构造时定每个投影层能不能用，每次调用按 token 数定融不融。

> [!IMPORTANT] 主张一：不做一套管全部算子的选择机制
> 一个算子层里选择点的个数应当由「绑什么」决定：绑持久布局的在构造或加载时选一次，绑本步属性的每次调用选，绑图的形状的在编译时选，什么都不绑的任选一个时间点。同时绑两种东西的拆成两个选择点，各用各的输入。不为了「看起来是一套」把它们合进同一个调用入口。

后面各章的主张只针对偶然的差异和并存的壳。

## 三、IR 为什么被撤

> **什么都不绑的小算子曾经有一层专门的统一机制，它解决了什么、代价是什么，为什么仍被撤掉？[^q3]**

时间点不能合并，范围缩小一些呢？只把什么都不绑的那一类收成一套，时间点上没有障碍。vLLM 做过这件事，就是 vLLM IR。它从 2026-04-01 加入，到 2026-10-23 标记弃用，不到七个月。

### 1. 它换来了什么

vLLM IR（`vllm/ir/`）在 `CustomOp` 和各家 kernel 之间加了一层：每个算子一份原语写的参考实现，各家实现登记在算子名下，一张优先级表决定用哪个，开编译时推迟到图上再替换。写法见[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「多一层的写法：vLLM IR」](/operator-integration-pytorch-and-vllm.html#4-多一层的写法vllm-ir已弃用)。

它有三项收益：

| 收益 | 在 v0.35.0 里怎样体现 | `CustomOp` 上是什么样 |
|---|---|---|
| 各家实现的接口逐字相同 | `register_impl` 拿实现的 schema 和参考实现的比，参数的名字、类型、默认值有一处不同，导入时就抛 `ValueError` | `forward_cuda`、`forward_hip` 各写各的签名，对不上要到调用时才知道 |
| 登记了就进入比对 | `tests/kernels/ir/test_layernorm.py` 的 `test_impls` 遍历当前平台可用的每个实现，和参考比（[「每个实现与参考实现比」](/operator-integration-pytorch-and-vllm.html#2-每个实现与参考实现比)） | 每个平台手写用例 |
| 部署者能写完整顺序 | `--ir-op-priority.rms_norm=…`，表尾必有 `native`，最终的表打在 info 级 | 只能整类开关 |

Table: vLLM IR 的三项收益（vLLM v0.35.0）

按[四个条件](/multiple-implementations-selection-and-fallback.html#2-各套机制做到了几条)衡量，它是 v0.35.0 里满足得最多的一套。

### 2. 付出了什么

| 代价 | v0.35.0 里能看到的 |
|---|---|
| 多一层要维护的东西 | 一个小算子原来只有层类里的几个 `forward_*`；现在另有算子定义、每家一份 provider 登记、各平台的优先级表、把节点换成实现的 [lowering](# "tip: 把高一层的表示换成低一层的具体实现。这里指把图里的 IR 算子节点换成某个实现的调用。") pass |
| 调用路径多一层 | H100 上不开编译时，一次 RMSNorm 调用经过三层选择：`CustomOp` 选方法、IR 选实现、PyTorch Dispatcher 选设备上的 kernel |
| 多一批编译 pass | `vllm/compilation/passes/ir/` 下有三个 pass 文件：`lowering_pass.py`、`inplace_functionalization.py`、`clone_elimination.py` |
| 别的机制要跟着它改 | `passes/fusion/` 下 9 个文件引用 IR 算子：8 个融合 pass 的匹配模式写在它上面，外加辅助的 `matcher_utils.py`<br/>编译缓存键要把各算子的优先级表和每个实现所在源文件的哈希算进去 |
| 迁移慢 | 这层机制 2026-04-01 加入<br/>v0.28.0（2026-08-24）时 `vllm/ir/ops/` 下有 2 个算子<br/>v0.35.0（2026-12-08）时有 5 个；同一版本里 `CustomOp` 的子类是 46 个 |

Table: vLLM IR 这一层的代价（vLLM v0.35.0）

怎样把这些引用一处处拆掉，见本系列[《算子的准入与生命周期》的「一次进行中的弃用：vLLM IR」](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)；编译缓存键的一侧见[《算子的运行与排障》的「编译器要什么」](/operator-runtime-and-troubleshooting.html#四编译器要什么)一章。五个算子是 `rms_norm`、`fused_add_rms_norm`、`gelu_and_mul_sparse`、`rotary_embedding`、`rotary_embedding_query_only`。

### 3. 上游给出的理由

弃用的第一步是 [PR #63371](https://github.com/vllm-project/vllm/pull/63371)（2026-10-23 合并），它没有写理由。理由在更早的 [RFC #42770](https://github.com/vllm-project/vllm/issues/42770)（WoosukKwon，2026-05-15）和它下面的讨论里，归纳成三条：

1. **抽象让代码变难读、难优化**。维护者不愿意为了融合和选 kernel 直接改模型代码，于是积累了一层层抽象和编译 pass，「ultimately made the code opaque and hard to optimize」；
2. **模型代码里直接写融合之后，这一层用处不大**。RFC 说没有什么理由再发展 `CustomOp` 和 vLLM IR；
3. **被选的小算子不再单独出现**。WoosukKwon 5 月 28 日在讨论里说，新模型里的 RoPE 和 RMSNorm 都和别的算子融在一起，几乎不单独执行，给它们留一个选实现的开关只会让用户困惑；而融合的组合一直在变，标准化「nearly impossible」。

第三条最具体，画出来是这样：

![小算子融进别的算子以后，单独给它排的优先级没有对象](/img/in-post/an-ideal-operator-selection-layer-vanishing-op.svg)

**说明**：

- 分开写时，部署者写 `--ir-op-priority` 把 `rms_norm` 排成别的顺序，图里那个 RMSNorm 就换一个实现；
- 融合之后，模型代码里没有单独的 `rms_norm` 了，同样的参数照样能写，但换不到任何东西。这就是 WoosukKwon 说的「只会让用户困惑」；
- 后三行是他举的三个融合名。每换一种融合就是一个新算子，给 `allreduce_rms` 登记的实现，到 `allreduce_rms_quant` 用不上，得重新写、重新登记。

讨论里也有不同意见：

- ProExpertProg 认为「几乎不可能」说重了：你能给这些融合起名字，就说明算子可以按名字来管；
- BadrBasowid 指出，一个融合算子有多个实现时，手工逐层挑最好的很难，最后还是需要某种自动选择的包装，做出来会很像 vLLM IR。

### 4. 说明了什么

IR 没有尝试统一时间点，所以它的弃用不是主张一的依据，那条的依据是绑的东西。它说明的是另外两件事：

- **统一可以让一层机制自己做得好，保证不了它留得住**。IR 只要改变了调用路径、带进来自己的 pass，上一级结构一变（融合写进模型代码，被选的算子不再单独出现），它就从收益变成成本；
- **抽象的成本不只在它自己的代码里**。融合 pass 的模式、编译缓存键、测试目录、CI 步骤都跟着它长，撤掉时要[沿引用链倒着拆](/operator-admission-and-lifecycle.html#6-一次进行中的弃用vllm-ir)。

由此得到后面三章共同遵守的两条限制：**不改变调用路径，不引入新的中间表示和 pass**。IR 的三项收益里，前两项（接口有约定、登记了就进比对）不需要中间表示也能做到，第四章接着讲；第三项归第五章。

## 四、该统一的底座之一：契约

契约指一个算子「算出什么才算对」的约定：参考语义、容忍度，以及用它们验证实现的测试。数值契约本身的内容（规约顺序、批不变、精度格式）见本系列的[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html)，本章只讨论它**写在哪、谁来用**。

### 1. 现状：参考语义与容忍度写在哪

vLLM 的九类算子，参考语义和容忍度各在哪、取多少，全表在[附录](#4-各类算子的契约现在写在哪)。其中四类：

| 算子类 | 参考语义 | 容忍度写在哪 | 新实现怎样进入比对 |
|---|---|---|---|
| IR 算子 | 生产代码里的 `native` | `vllm/ir/tolerances.py`，按数据类型成表 | 自动 |
| 低比特线性层 | 激活乘解量化后的权重 | 各 kernel 自己的测试文件，三个 kernel 三种判法 | 每个 kernel 写一个测试文件 |
| attention 后端 | 连续的 K、V 上用 `flex_attention` | 一个测试文件里的字面量 | 改测试文件里的名单 |
| 采样 | 过滤后 logits 的 softmax | 不是容忍度，是卡方检验 | 手写测试类 |

Table: 四类算子的契约现在写在哪（vLLM v0.35.0）

**说明**：

- **每一类都有参考语义**。把一份原语写的实现当基准、别的实现和它比，这个做法不挑机制：IR 的 `native`、`CustomOp` 的 `forward_native`、MoE 的 `torch_experts`、attention 测试里的 `flex_attention`、LoRA 的逐 adapter 循环、SSM 的逐 token 递推担的是同一个角色；
- **容忍度取值不同，多数有理由**。线性层几千项的累加顺序不同，MoE 层串了两次矩阵乘和一次激活，Machete 的 `atol` 随累加维度的平方根增长，采样根本不能逐值比较。这些差异属于第二章的「必然」；
- **容忍度写在哪，没有理由**。只有 IR 的五个算子把容忍度写在生产代码旁边、按数据类型成表，其余都是各个测试文件里的字面量。结果同一个 `rms_norm` 有两套：`tests/kernels/core/` 用手写的 1e-2 / 1e-2，`tests/kernels/ir/` 用按数据类型查的默认值，同一份输出可能一边过、一边不过，见[《数值契约与训推一致》](/numerical-contracts-and-train-inference-consistency.html#13-同一个算子可能有两套容忍度)；
- **新实现进不进比对，取决于写在哪一套里**。IR 是登记了就进；MoE 要加一行；attention 的名单写在测试文件里，树外用 `register_backend` 登记的后端不在名单上；线性层每个 kernel 自己写测试。

### 2. 主张：契约跟着算子走，登记的实现自动进入比对

> [!IMPORTANT] 主张二：每个算子一份契约，写在算子旁边
> 不论哪一类算子，都应当把三项写在一处：一份可执行的参考语义；按数据类型给出的容忍度，或者这类算子自己的判定方式（逐位相等、统计检验）；一个测试入口，对「登记在这个算子名下的全部实现」逐个比对。新实现登记上就进入比对，不需要再改测试文件。

以 `qkv_proj` 用的 W4A16 矩阵乘为例，一份契约是这样的：

![W4A16 矩阵乘的一份契约，和登记在它名下的三个实现](/img/in-post/an-ideal-operator-selection-layer-contract-beside-op.svg)

**说明**：

- 参考语义是「每个权重乘自己那组的 scale，再乘输入」，用 PyTorch 原语写，不管布局、不管快慢；
- 判定方式沿用 vLLM 测 Marlin 的写法：相对平均误差小于 0.04。Machete、Triton 现在各用另一种判法，放到一份契约里要先选定一种，或者允许某个实现写明理由后单独放宽；
- Acme 是一个虚构的插件实现，每行只用了第一组的 scale。形状、类型都对，运行时不报错，只有和参考比才看得出来。第九章的脚本里真的跑了这样一个。

它解决的具体问题有三个：

1. **容忍度被重复书写**。`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 里手写了一组容忍度，数值和 `vllm/ir/tolerances.py` 的默认表相同，却没有引用那张表。默认表改了，这里不会跟着变。`vllm/ir` 删除之后这张表搬到哪，上游还没有说；
2. **树外实现测不到**。插件登记的 attention 后端、线性层 kernel 不在主仓库的测试名单里，插件要自己抄一份参考实现和容忍度。契约成了算子的一部分，插件可以直接拿主仓库的参考语义和容忍度跑自己的实现；
3. **「一个算子」的边界有了定义**。WoosukKwon 说融合的组合一直在变、难以标准化。一份契约恰好回答「这两个融合算子是不是同一个」：参考语义相同就是同一个算子的两个实现，不同就是两个算子。

### 3. 代价与阻力

- **参考语义不等于兜底**。第二章说过，绑持久布局的选择点没有兜底是有理由的。契约里的参考语义只承担测试基准的角色，要不要同时登记成一个运行时的候选，由各选择点自己决定。attention 的参考实现需要一份连续的历史 K、V，放不进分页的 KV cache，本来也当不了候选；
- **判定方式不止一种**。容忍度表装不下采样（统计等价加严格的支撑集）、有损的 all-reduce（按量化档位给容忍度）和带递推状态的 kernel（输出和写回的状态都要比，中途导出的状态要逐位相等）。契约的形状只能统一到「参考语义、判定方式、测试入口」这三项，判定方式要允许是一段代码；
- **模型专属的融合算子，参考语义由谁写**。`moe_combine_allreduce_rms` 这类只在一两个模型里出现的组合，参考语义就是「几个已有算子的参考语义串起来」。写起来不难，难的是要求每个融合算子都交这一份；
- **容忍度集中以后改一处影响一片**。放宽 bf16 的默认值会同时放宽所有用默认值的算子。IR 的做法是默认值加逐算子的 `override_tolerance`，覆盖时要在算子文件里写明理由（[《数值契约与训推一致》的「容忍度：差多少还算对」](/numerical-contracts-and-train-inference-consistency.html#1-容忍度差多少还算对)）。

## 五、该统一的底座之二：选择协议

> **不统一「什么时候选」，还能统一「怎么选」里的哪些东西？[^q4]**

### 1. 现状：`qkv_proj` 的一次选择留下了什么

H100 上 Llama 3 8B GPTQ 4 bit 的 `qkv_proj`，要从 CUDA 的七个候选里选一个，从前往后问：

- `CutlassW4A8LinearKernel` 拒绝：它只支持 FP8 的激活；
- `MacheteLinearKernel` 接受，选中，后面五个不再问。

下图上半是这次选择的经过，下半左边是它现在留下的东西，右边是按本章的主张应当留下的（第 2 节细讲）：

![qkv_proj 的一次选择现在留下什么，按主张留下什么](/img/in-post/an-ideal-operator-selection-layer-record.svg)

部署者事后想回答三个问题，在 v0.35.0 里能拿到的是：

| 问题 | v0.35.0 里能拿到的 |
|---|---|
| 这一层选了谁 | 有：加载完模型，info 级打一张汇总表，把 attention、线性层、MoE 各层选中的类名按层名合并列出（`model_loader/utils.py` 的 `log_layer_backends`） |
| 为什么没选排第一的 | 没有：选择成功时 `failure_reasons` 随函数返回被丢弃<br/>只能把这一层的配置代进那个 kernel 的 `can_implement` 自己推 |
| 同一次部署里别的选择点选了谁 | attention、MoE 在同一张汇总表里<br/>`CustomOp` 读 `_forward_method`<br/>LoRA 的 wrapper、GDN prefill 的 kernel 看 info 日志<br/>all-reduce、通信与 GEMM 的重叠、采样、SSM 的 decode kernel 某一次走了谁不记录 |

Table: H100 上 qkv_proj 的一次选择之后，部署者能查到的东西（vLLM v0.35.0）

出处：[《低比特线性层》的「怎样确认每一层选中了哪个 kernel」](/low-bit-linear-layer-operators.html#3-怎样确认每一层选中了哪个-kernel)和[《多实现的选择与回退》的「找到第一个就停，还是全都问一遍」](/multiple-implementations-selection-and-fallback.html#3-找到第一个就停还是全都问一遍)。按症状排查时要到几处不同的地方去查，见[《算子的运行与排障》的排障一章](/operator-runtime-and-troubleshooting.html#九按症状查)。

要改的话，需要的零件 v0.35.0 里都有，只是各在各处：带理由的能力声明在线性层和 MoE 里，成功时保留拒绝理由在 attention 里，把结果汇总在一处的是那张 info 级的表，写完整顺序在已弃用的 IR 里（[逐项的先例](#5-选择协议各个零件的先例)）。

### 2. 主张：统一接口形状，不统一调用时机

#### 2.1 四个环节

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

#### 2.2 候选与记录的形状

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

`qkv_proj` 的那一次选择，按这个形状留下的就是第 1 节图里右下的四行。`rejected` 里只有 `CutlassW4A8LinearKernel` 和它给的理由；部署者没有设任何覆盖，所以 `overridden_by` 为空。排在 `MacheteLinearKernel` 后面的五个候选不收，它们没有输给谁，只是没轮到。

#### 2.3 解决了什么

1. **「为什么没选更靠前的」有了答案**，不用把配置代进 `can_implement` 手推；
2. **一次部署的全部选择在一处**。v0.35.0 的汇总表已经收了线性层、attention、MoE 三类。各选择点都产出同样形状的记录以后，`CustomOp`、LoRA、SSM 的 kernel 能进同一张表，每一行还能带上拒绝理由；
3. **覆盖入口不用逐个学**。现在换线性层 kernel 用 `--linear-backend` 加一个环境变量，换 attention 用 `--attention-backend`，开关 all-reduce 的候选用另一组环境变量。有序名单加禁用名单的写法能表达「Marlin 排在 Machete 前面，保留 Machete 作后备」，现有的入口表达不了；
4. **拼错的名字会报错**。`VLLM_DISABLED_KERNELS` 里拼错的类名不报错，只是什么都没禁掉（[《多实现的选择与回退》的「写在环境变量里」](/multiple-implementations-selection-and-fallback.html#3-写在环境变量里)）。名单按选择点登记过的候选名校验，就能在启动时发现；
5. **写在层里的 kernel 选择有了名字**。线性注意力与 SSM 有四处选 kernel 的地方（GDN 和 Mamba2 的 prefill 与 decode），现在都写在层的代码里，检查方式和覆盖入口各不相同。按协议，每处都是一个有名字的选择点，部署者用同一种名单覆盖。

编译缓存键这一条，v0.35.0 已经做到：`vllm/envs.py` 登记的环境变量和 `VllmConfig` 的编译因素都在键里，开关一变缓存就失效。主张里只需要保持这一点：新的覆盖入口放在配置里，随配置进键，不另开不进键的旁路。

> [!NOTE] 训练侧的一个先例：Transformer Engine 的 FP8 recipe
> 训练侧有一处选择在形状上已经接近这个协议：[Transformer Engine](# "tip: 简称 TE，NVIDIA 的 Transformer 训练加速库，提供 FP8 训练与融合算子。") 的 FP8 训练 recipe（[《多实现的选择与回退》的附录](/multiple-implementations-selection-and-fallback.html#1-按机制查)、[《低精度训练算子：FP8 与 NVFP4》的「换传给 `autocast` 的对象」](/low-precision-training-operators.html#1-te换传给-autocast-的对象)）。
>
> - 候选是五个 recipe 类，平台给默认：不传 recipe 时 `get_default_fp8_recipe` 按算力选；
> - 调用方覆盖：把 recipe 对象传给 `te.autocast`，几个 autocast 可以分段包住不同的层；
> - 每个 recipe 一个硬件检查函数，进入 autocast 时由 `check_recipe_support` 调，不满足就抛 `RuntimeError`，消息写明要求的算力或 CUDA 版本；
> - 没有兜底，因为换一种 recipe 就换了 scale 的算法，训练的数值跟着变。这正是协议把「全被拒时怎么办」留给各选择点的理由。
>
> 它也有协议要纠正的地方：默认值有两个来源。直接用 TE、不传 recipe 时，B200 上是 MXFP8；经 Megatron-LM、不设 `--fp8-recipe` 时是 delayed scaling。同一块卡、同一个「默认」，结果不同。

### 3. 每步才定的选择点怎样用这个协议

每步的选择点不能每次调用都产出一条记录再写日志。v0.35.0 里每步在候选之间选的有五处：all-reduce、通信与 GEMM 的重叠、采样（两次二选一）、MoE 的分块参数、线性注意力与 SSM 的 decode kernel。LoRA 的编号表也每步重建，但它换的是数据，kernel 不换，不算这里的选择点；它要记的只有启动时选了哪个 wrapper，那条 info 日志已经有了。协议在这里的落法是：

- 候选的 `supports` 每次调用求值，选择方不构造记录对象，只给「选择点、输入分桶、候选」这个三元组的计数器加一（下图）；
- 启动时照常产出一条一次性的记录：这个选择点有哪些候选通过了 `supports_platform`，哪些没有、为什么。all-reduce 现在的 info 日志（可用的候选列表）就是这条记录的一半，缺的是被排除的候选和理由；
- 开了 CUDA Graph 时，图内的选择只在捕获每张图时执行一次，重放时不执行 Python，计数器数到的是捕获次数。这时该记的是「每个捕获尺寸选了谁」，它是一次性的记录，可以走日志；
- 哪些 batch 走图因模型而异。混合模型里只要有一层 GDN，图就只用于纯 decode 的 batch；混着 prefill 的 batch 每步都真的执行选择，计数器数到的才是执行次数（[《多实现的选择与回退》的「CUDA Graph 和编译会改变时间」](/multiple-implementations-selection-and-fallback.html#4-cuda-graph-和编译会改变时间)）。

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
- **协议要有人维护**。`Verdict`、`SelectionRecord` 和选择循环一旦成了公共代码，九张线性层的表、九个 MoE oracle、attention 的选择器都依赖它，改它要所有选择点的维护者同意。第十章回到这一点。

## 六、该统一的底座之三：树外登记

### 1. 现状：插件面对的十三个入口

一个树外硬件插件想把自己的实现接进 vLLM，按想换的东西不同，要面对十三个入口。完整清单在[附录](#3-插件入口的完整清单)，其中三个：

| 插件想换的东西 | 入口 | 形式 | 限制 |
|---|---|---|---|
| 低比特线性层的 kernel | `register_linear_kernel` | 调用一个登记函数 | 只能追加到表尾 |
| MoE 的专家实现 | `Platform.get_moe_backends` | 平台类的方法，返回字典 | 只有 FP8 接了；排在树内候选前面 |
| 融合采样 | 没有入口 |  | 要改树内的四处 |

Table: 插件入口里的三个例子（vLLM v0.35.0）

**说明**：

- **入口有十三个，形式有四种**：覆盖平台类的方法、返回类路径字符串；覆盖平台类的方法、返回字典；调用一个登记函数；用装饰器按类名登记。四种形式对应的不是四种需求：往线性层的表里加候选是函数调用，往 MoE 的表里加候选是返回字典，其实是同一件事；
- **覆盖面各有缺口**：线性层九张表缺一张，MoE 九个 oracle 只接了一个，线性注意力与 SSM 能换后端、后端之下的 kernel 没有专门的入口，采样和通信与 GEMM 的融合 kernel 没有入口；LoRA 只能整个换掉 wrapper；
- **位置由不得插件**：线性层只能追加到表尾，MoE 的树外候选排在树内的前面。两种规定相反，都没有给插件留「排在某个候选前面」的写法（下图）；
- **登记了还不一定用得上**：用 `CustomOp.register_oot` 登记的 `RMSNorm` 子类，要 `custom_ops` 里它的名字开着才走 `forward_oot`；开 Inductor 编译时默认是关的，而且名字要写类名 `RMSNorm`，写树内的 `rms_norm` 对不上（[《多硬件生态的形态与兼容》的「RMSNorm：登记插件的子类，确认开关打开」](/multi-hardware-ecosystems-and-compatibility.html#3-rmsnorm登记插件的子类确认开关打开)）；
- 本系列的[《多硬件生态的形态与兼容》](/multi-hardware-ecosystems-and-compatibility.html#3-llama-用到的四个扩展点)从插件作者的角度讲过其中四个入口怎样用。

![插件登记的候选排在哪：两种现状与主张](/img/in-post/an-ideal-operator-selection-layer-oot-position.svg)

**说明**：

- 左边是低比特线性层的 `mixed precision` 表。插件给 CUDA 加一个 W4A16 kernel，它排第八；H100 上 `MacheteLinearKernel` 排第二，它接受就结束了，插件的 kernel 登记成功却轮不到。部署者想用它，要用 `VLLM_DISABLED_KERNELS` 把前面能接的都禁掉；
- 中间是 MoE 的 FP8。插件的专家类先问，它接受就用它，树内的候选没有机会；
- 右边是第 3 节的主张：登记时写明位置，插件的 kernel 正好补在 Machete 接不了、本来要落到 Marlin 的那些层上。

### 2. 硬件厂商在 RFC 里的意见

RFC #42770 提出不再发展 `CustomOp` 之后，几家树外插件的维护者说明了这些入口对他们有多重要。

**vllm-gaudi（Intel Gaudi）的 PatrykWo**，2026-05-19：插件里自带 19 个模型；此外靠 `register_oot` 把自己的 kernel 换进上游共用的模型文件，一共 26 处登记。假如 `CustomOp` 删了又没有替代，唯一的办法是把关心的模型全部复制一份，这对他们是「a maintenance cliff」。

![插件靠登记换层；没有登记入口就只能复制模型文件](/img/in-post/an-ideal-operator-selection-layer-oot-seam.svg)

他还问了一个入口清单答不了的问题：量化这条最重的路径，换的不是模型直接调用的算子，而是量化的方法类（`LinearMethodBase`、`FusedMoEMethodBase`）。这些类上的 `register_oot` 拿什么来代替？

**M-Ethereal**（另一位树外插件的维护者），2026-05-21：希望保留一条有文档、成本低的扩展路径，能在层、算子、方法这一级换实现，而不是只能复制或重写整个模型。

**WoosukKwon** 5 月 28 日回复：长尾模型可以保留现有的做法，条件是依赖保持最小。RFC 正文里弃用两套机制的那一句也划掉了，改成为老模型保留它们。

### 3. 主张：插件面对三种扩展点

> [!IMPORTANT] 主张四：树外登记收成三种形状
> 插件应当只面对三种扩展点，每种一个写法：① 往某个选择点加候选：同一个登记函数，参数是选择点的名字、候选和它相对已有候选的位置（例如「排在 Marlin 前面」），候选自带第五章的能力声明；② 换整个层的类：`PluggableLayer.register_oot` 现在的写法；③ 换整个模型：`ModelRegistry.register_model` 现在的写法。每个选择点都应当能从 ① 进入。

它解决的具体问题：

1. **缺口有了统一的补法**。线性层缺的那张表、MoE 没接的八个 oracle、线性注意力与 SSM 层里的 kernel、采样，补的都是「这个选择点接受树外候选」这一件事，不用各设计一个入口；
2. **插件登记的候选和树内候选走同一个循环**，自动得到第五章的选择记录和第四章的契约测试；
3. **PatrykWo 的问题有了答案的方向**：量化方法类内部的分派是一个选择点（低比特线性层、MoE 专家实现已经是），插件往选择点加候选，不需要换掉方法类本身。

②、③ 两种 v0.35.0 已经是一个写法，主张里没有改动。

通信与 GEMM 的融合 kernel 不在 ① 的范围里。它替代的是「一个线性层 + 一次通信」，只有模型代码知道哪个线性层后面跟着通信，所以选择写在模型的前向里。别家硬件要用自己的融合 kernel，得在自己那一份模型代码里调。这是第七章讲的头部一轨的写法。

### 4. 交付方式不纳入统一

kernel 怎样打包和登记是两件事。v0.35.0 里 kernel 的交付方式有随 wheel 发布的扩展库（CUDA 的算子在 [stable ABI](# "tip: PyTorch 提供的一组跨版本保留的 C 接口。扩展只通过这组接口访问张量，编一次就能配多个 PyTorch 版本。") 的 `_C_stable_libtorch` 里）、运行时编译的 Triton 与 FlashInfer 的 [JIT](# "tip: just-in-time，运行时第一次用到才编译；对应的 AOT 是 ahead-of-time，构建时提前编译好。") 模块、pip 钉版本的外部包，各自的构建链和缓存方式不同（本系列[《依赖、构建与交付》](/dependencies-build-and-delivery.html#四jit-与-aot二进制在什么时候编出来)）。这些差异来自工具链，属于「必然」的一类，本文不主张统一。

要保持的只有一条已经成立的事实：CUDA 算子从 `_C` 扩展迁到 `_C_stable_libtorch` 时，命名空间仍然叫 `_C`，`torch.ops._C.rms_norm` 这个名字和它的 schema 没有动，调用它的代码一行不用改（[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「交付」](/operator-integration-pytorch-and-vllm.html#七交付sowheel-与-stable-abi)）。**契约和登记用的名字不随交付方式变**，是交付方式可以各自演化的前提。

### 5. 代价与阻力

- **扩展点是对外的承诺**。`docs/design/plugin_system.md` 的「Compatibility Guarantee」一节只承诺文档里列出的插件接口会保持可用，插件自己负责和目标版本兼容。入口收成三种，每一种的签名就更难改；
- **让插件指定位置，会让插件之间互相影响**。两个插件都要求排在第一，谁赢要有规则。v0.35.0 的规定（线性层一律表尾、MoE 一律在前）粗，但没有这个问题；
- **现有插件要迁移**。vllm-gaudi 一家就有 26 处 `register_oot`。PatrykWo 在同一条评论里要求的顺序是先有替代、再给一个版本的弃用期、最后删除，否则每个插件都要在同一个版本里重写。

## 七、头部模型与长尾模型分轨

> **模型代码按硬件分开以后，共用的算子层还剩下什么要共用？[^q5]**

### 1. 两份 RFC 定下的方向

模型和硬件两两组合，两份 RFC 各管一块：

![两份 RFC 各管哪些「模型 × 硬件」的组合](/img/in-post/an-ideal-operator-selection-layer-two-tracks.svg)

**RFC #42770**（WoosukKwon，2026-05-15）管用量最大的模型加最主流的硬件：

- 不再依赖整图 `torch.compile`，融合直接写进模型代码；
- 模型代码按硬件厂商分开。一份定义在所有硬件上都跑得好是不现实的理想，因为不同硬件适合不同的融合方式；共用一份，为一家改的代码还容易弄坏另一家。

**RFC #44219**（zou3519，2026-06-01）是它的后续，管其余的组合：

- 每个模型都应当有一份和硬件无关的定义，由社区在主仓库里维护。硬件厂商可以用它，也可以自己写一份；
- 保留 `CustomOp` 机制；
- 两边隔离：硬件无关的定义不能影响硬件专属的定义。

两份 RFC 管的就是头部模型和长尾模型两头；头部模型在非主流硬件上，也归长尾这一头。讨论里多位参与者都说这两条路是互补的。

### 2. v0.35.0 里的三种模型定义

tdoublep 2026-08-27 在 RFC #44219 下写了一份进展说明，把当时的状况概括为三种模型定义共用一批层。对着 v0.35.0 的目录，是这样的：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：vLLM v0.35.0 里的三种模型定义与它们取用的层（依据 RFC #44219 下 2026-08-27 的进展说明与 v0.35.0 的目录）
flowchart TB
    M1["<b>按硬件分开的模型目录</b><br/>• vllm/models/ 下 20 个模型<br/>• 19 个有 nvidia/，15 个有 amd/，2 个有 xpu/，1 个有 cpu/<br/>• 融合与分派直接写在模型代码里"]
    M2["<b>共用的模型定义</b><br/>• vllm/model_executor/models/<br/>• 125 个文件带 support_torch_compile 装饰器"]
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

- 目录数的出处是[《算子的实现路线》的「融合交给编译器，还是写进模型代码」](/operator-implementation-routes.html#2-融合交给编译器还是写进模型代码)。20 个模型一共 37 个厂商子目录；
- 「仍然取用」是那份进展说明的原话：「The flat models also include model and hardware specific layers and ops, but they do still consume these shared layers.」
- 两头对共用的层要求相反。同一份说明写道，按硬件分开的这一路想改掉层的实现、不再保证能被 `torch.compile` 编译，因为这样做头部模型的优化更快；树外插件和 Transformers 建模后端却靠编译得到性能。所以另起了一套硬件无关的层，要求可编译、可定制、与硬件专属的路径隔离；
- 长尾这一路的去向也在变。说明里写的是：之后模型要么走按硬件分开的目录，要么走 Transformers 建模后端，`vllm/model_executor/models/` 下的定义会逐步移除；
- 讨论末尾留着一个没有结论的问题：「What is the right long-term mechanism for extensibility: CustomOp, PluggableLayer or vLLM IR?」ProExpertProg 同一天提议为这个问题单开一份 RFC。两个月后 PR #63371 弃用了三个选项里的 vLLM IR。

头部这一路的选择直接写在模型文件里。例如 `vllm/models/minimax_m3/nvidia/sparse_attention_flashinfer.py` 开头的一行 `_IS_SM90 = current_platform.is_device_capability(90)`，后面的代码按它分支。这类选择不经过任何候选表，部署者不改代码换不掉，日志里也看不到；换来的是模型作者能直接读到这一步在这块卡上调的是哪个 kernel（得失见[「写在模型代码里」](/multiple-implementations-selection-and-fallback.html#1-写在模型代码里)）。

### 3. 主张：两轨共用 kernel 与契约，分开的只是谁来决定

> [!IMPORTANT] 主张五：分轨分的是决定权，不是算子库
> 两轨的区别应当只在「谁来决定用哪个实现」：头部模型由模型代码在调用点决定，长尾模型由选择点决定。两轨应当共用同一批 kernel（作为有名字、有 schema 的算子），以及第四章的同一份契约测试。头部模型可以不经过选择点，不可以不经过契约。反过来，共用的层不应当为某一个头部模型的特例加参数。

它针对的具体问题：

1. **头部模型的融合算子同样要和参考比**。第四章举过 `tests/models/qwen3_5/` 下把容忍度写成字面量的例子。v0.35.0 的 `tests/models/` 下已经有按模型分的测试目录，这些测试用的参考语义和容忍度应当来自和长尾一轨相同的契约；
2. **写给头部模型的 kernel，长尾一轨用得上**。amukho 从 CPU 后端的角度提过：SSM 模型的 CPU kernel 已经在两个模型家族之间复用，与其按模型存放 kernel，不如每家硬件一套、供多个模型调用。kernel 登记成有名字的算子，才能既被头部模型直接调用，又作为长尾一轨某个选择点的候选；
3. **共用的层不再跟着模型变体膨胀**。`FusedMoEFactory` 有 56 个参数，其中一批是为某一类模型加进来的，每个专家实现要么支持它们，要么在能力声明里拒绝（[《多实现的选择与回退》的「整层的 MoE：什么时候值得」](/multiple-implementations-selection-and-fallback.html#3-整层的-moe什么时候值得)）。有了头部一轨，这类特例应当留在那个模型自己的目录里。

### 4. 分轨的代价

- **每个模型、每种硬件一份代码**。v0.35.0 里 20 个模型已经有 37 个厂商子目录。ProExpertProg 2026-05-15 在 RFC #42770 下的意见：重复的定义会各自积累 bug，维护成本随时间上升。[同一个模型的修复要在几份代码里各改一次](/multiple-implementations-selection-and-fallback.html#1-写在模型代码里)；
- **头部模型里的选择不可配置、不可观测**，这是 RFC 有意接受的；
- **两轨的层正在分开**。主张里「共用同一批 kernel」能成立的层级是 PyTorch 算子（`torch.ops._C.*` 这一层），不是 `vllm/model_executor/layers/` 下的层：上一节说过，两头对层的要求相反，硬件无关的层已经另起一套；
- **头部模型还用不用共用的层，没有定论**。有人在 RFC #42770 下问过：以后的头部模型是继续用 `RowParallelLinear`、`FusedMoE` 这些共用的层，还是完全自成一套？到 issue 关闭时没有人回答。

## 八、总图与逐项对照

### 1. 三层的总图

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：按本文主张组织的算子层：两轨的模型定义、按绑的东西分的选择点、三项共用的底座（设计主张，不是 vLLM 现有结构）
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
    subgraph BASE["下层：三项统一的底座"]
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

- 中层的前四格按「绑什么」分，同一类算子可以出现在两格里：MoE 层绑两种东西，所以既在第二格（专家实现）又在第三格（分块参数）；all-reduce 每次调用选，其中一部分又被融合 pass 提前到了编译期；
- LoRA 没有单独画：一个平台一种 wrapper，每步换的只是编号表；
- 头部模型的那条边绕过了中层，所以也绕过了选择协议和树外登记这两项底座，但落到 kernel 库以后仍然受契约约束。这是主张五的图示；
- 图里没有画时间。各格的时间点见[《多实现的选择与回退》里按一次启动排开的那张图](/multiple-implementations-selection-and-fallback.html#3-一次启动里的先后)。

### 2. 现状与主张的逐项对照

| 项目 | v0.35.0 的现状 | 主张 | 主张的代价 |
|---|---|---|---|
| 选择点的个数与时间点 | 十四个，时间点由绑的东西决定；LoRA、线性注意力与 SSM、MoE、通信与 GEMM 的重叠各拆成两到三处 | 不变 | 无 |
| 什么都不绑的小算子 | `CustomOp` 与已弃用的 IR 并存，IR 计划迁回 `CustomOp` | 一个选择点，不另加改变调用路径的层 | 放弃编译时再选；开编译时仍然整类停用、走参考实现 |
| 参考语义 | 每类都有，分散在生产代码和测试工具里 | 每个算子一份，写在算子旁边 | 模型专属的融合算子也要交 |
| 容忍度 | IR 的 5 个算子有按数据类型的表，其余是测试文件里的字面量 | 默认表加逐算子的覆盖；判定方式可以是代码 | 改默认值影响一片 |
| 新实现进入比对 | IR 自动；MoE 加一行；attention 改名单；线性层、LoRA、线性注意力与 SSM 每个 kernel 自己写 | 登记了就进 | 每个选择点要能枚举自己的候选 |
| 能力声明 | 五种形式，两种带理由；线性注意力与 SSM 的检查写在层里，一套里混着三种 | 平台检查与请求检查分开，都带理由 | 每个候选补理由；热路径上理由要是常量 |
| 成功时的拒绝理由 | attention 与 MoE 在 debug 日志；线性层丢弃 | 进选择记录 | 一次性的选择改成全部求值 |
| 选中了谁 | attention、线性层、MoE 进 info 级的汇总表；其余的各打一行、只在 debug 或不记录 | 每个选择点都进这张表，带上理由 | 启动日志变长 |
| 每步的选择走了谁 | 不记录 | 按（选择点，输入分桶，候选）计数；CUDA Graph 下记每个捕获尺寸选了谁 | 热路径上多一次计数；没有先例 |
| 部署者的覆盖 | 分布在五个配置类、`additional_config` 和环境变量里；只有 IR 能写完整顺序 | 按选择点的名字给有序名单和禁用名单；名字校验 | 每步的选择点只开放禁用名单 |
| 树外登记 | 十三个入口，四种形式，覆盖面有缺口 | 加候选、换类、换模型三种 | 对外承诺更重；现有插件要迁移 |
| 交付方式 | 扩展库、JIT、pip 钉版本并存 | 不统一；名字与 schema 不随交付方式变 | 无 |
| 头部模型里的选择 | 写在模型代码里，不可配置、不可观测；通信与 GEMM 的重叠也写在这里，只留了环境变量做整体开关 | 不变 | RFC 已接受 |
| 头部模型的契约测试 | 各模型的测试目录里各写各的 | 和长尾一轨用同一份契约 | 谁来要求、谁来检查没有着落 |

Table: 现状与主张的逐项对照（现状一列为 vLLM v0.35.0 的事实，其余两列为本文的主张）

## 九、一个选择点按主张改完

> **把主张落到一张真实的候选表上，部署者和插件作者能多做什么？[^q6]**

选低比特线性层的 `mixed precision` 表来改，它就是 `qkv_proj` 用的那一张。候选照 v0.35.0 的 CUDA 表简化：七个留四个，条件只留形状和激活类型。[《多实现的选择与回退》](/multiple-implementations-selection-and-fallback.html#六自己写一个选择层)写过一个最小的选择层，已经能留下拒绝理由、禁用候选、点名要某一个；这里在它上面补有序名单、名字校验、插件的位置和契约。完整脚本是 [`operator-engineering/ideal-selection-layer/`](https://github.com/arganzheng/ai-learning-labs/tree/main/operator-engineering/ideal-selection-layer) 里的 `one_point_refactor.py`。

### 1. 改造前后各选中谁

三个层，三种情形：

![同一张候选表改造前后，三个层在三种情形下各选中谁](/img/in-post/an-ideal-operator-selection-layer-before-after.svg)

**说明**：

- 默认情形前后相同：协议不改变默认的选择；
- 部署者想先用 Marlin 时，改造前唯一的办法是把 Machete 禁掉，于是只有 Machete 能接的 C 层在启动时报错；改造后 Machete 仍在名单里，C 层退到它；
- 插件登记以后，改造前排在表尾，三个层都被前面的候选接走；改造后它排在 Marlin 前面，正好接住 Machete 接不了的 B 层。

### 2. 改了哪些代码

改造前的选择循环照 `choose_mp_linear_kernel` 写：

```python title="one_point_refactor.py：改造前的选择循环"
def old_choose(table, layer, disabled=()):
    failure_reasons = []
    for k in table:
        if k.name in disabled:
            failure_reasons.append(f"{k.name} 被环境变量禁用")
            continue
        why = k.can(layer)
        if not why:
            return k                       # 选中就返回，failure_reasons 随函数一起消失
        failure_reasons.append(f"{k.name} {why}")
    raise ValueError("；".join(failure_reasons))
```

改造后，候选表变成一个有名字的选择点：

```python title="one_point_refactor.py：改造后的选择点"
class SelectionPoint:
    def __init__(self, name, contract):
        self.name, self.contract, self.candidates = name, contract, []

    def register(self, cand, before=None):
        names = [c.name for c in self.candidates]
        self._check([before] if before else [])
        self.candidates.insert(names.index(before) if before else len(names), cand)

    def _check(self, names):
        known = [c.name for c in self.candidates]
        for n in names:
            if n not in known:
                raise ValueError(f"{self.name} 没有叫 {n} 的候选，已登记的有 {known}")

    def _walk(self, layer, order, disabled):
        by_name = {c.name: c for c in self.candidates}
        rejected = []
        for n in [*order, *(n for n in by_name if n not in order)]:
            v = Verdict(False, "被部署者禁用") if n in disabled else by_name[n].supports(layer)
            if v.ok:
                return n, rejected
            rejected.append((n, v.reason))
        return None, rejected

    def select(self, layer, order=(), disabled=()):
        """order：排到最前面的候选，没写到的按默认顺序接在后面；disabled：禁用名单。"""
        self._check([*order, *disabled])
        chosen, rejected = self._walk(layer, order, disabled)
        if chosen is None:
            raise ValueError(f"{self.name} / {layer.name}：" + "；".join(f"{n} {w}" for n, w in rejected))
        default, _ = self._walk(layer, (), ())
        changed = f"order={list(order)} disabled={list(disabled)}" if chosen != default else ""
        return SelectionRecord(self.name, layer.name, chosen, rejected, changed)
```

**说明**：

- `register` 是插件唯一要调的函数，`before` 写明排在谁前面，不写就和现在一样排在表尾；
- `_check` 校验名字，`register`、`order`、`disabled` 三处共用；
- `_walk` 就是原来的循环，差别只在把已经记下的理由一起返回；
- `select` 多走一遍默认顺序，用来判断部署者的配置有没有改变结果，对应记录里的 `overridden_by`；
- 候选原来的条件函数一行没改，只是返回值包成 `Verdict`。模型代码调层、层调 kernel 的路径也没有变，守住了第三章的限制。

### 3. 查得到理由、排得了顺序、拼错会报错

```text title="one_point_refactor.py 的输出：前三段（Python 3.12.16，PyTorch 2.2.2，CPU）"
== 1. 选了谁，为什么 ==
前 A.qkv_proj → Machete
前 B → Marlin
前 C → Machete
后 A.qkv_proj → Machete [('CutlassW4A8', '只接 FP8 激活')]
后 B → Marlin [('CutlassW4A8', '只接 FP8 激活'), ('Machete', '输出维 6080 不是 128 的倍数')]
后 C → Machete [('CutlassW4A8', '只接 FP8 激活')]
== 2. 想让 Marlin 排在 Machete 前面，Machete 留作后备 ==
前 A.qkv_proj → Marlin
前 C → ValueError: CutlassW4A8 只接 FP8 激活；Machete 被环境变量禁用；Marlin 输入维 4160 不是 128 的倍数；TritonW4A16 输入维 4160 不是 128 的倍数
后 A.qkv_proj → Marlin [] order=['Marlin'] disabled=[]
后 C → Machete [('Marlin', '输入维 4160 不是 128 的倍数'), ('CutlassW4A8', '只接 FP8 激活')] （没有改变结果）
== 3. 名字拼错：Machette ==
前 A.qkv_proj → Machete
后 ValueError: linear/mixed_precision 没有叫 Machette 的候选，已登记的有 ['CutlassW4A8', 'Machete', 'Marlin', 'TritonW4A16']
```

**说明**：

- 第 1 段：改造前只知道 B 层用了 Marlin，改造后多一句「输出维 6080 不是 128 的倍数」。部署者由此知道，不是 Machete 没装好，是这个形状它接不了；
- 第 2 段：同一个 `order=["Marlin"]`，在 A 层改变了结果，记录里写着是哪项配置；在 C 层没有改变，`overridden_by` 为空，拒绝理由里能看到 Marlin 为什么没接；
- 第 3 段：`Machette` 多了一个 t。改造前照样选中 Machete，部署者以为禁掉了；改造后启动时就报错，并列出已登记的名字。

### 4. 插件的位置，和一个算错的实现

插件登记的 Acme 有一处错：每行只用了第一组的 scale（第四章那张图里的同一种错）。

```text title="one_point_refactor.py 的输出：后两段（Python 3.12.16，PyTorch 2.2.2，CPU）"
== 4. 插件登记一个 W4A16 kernel ==
前 [('A.qkv_proj', 'Machete'), ('B', 'Marlin'), ('C', 'Machete')]
后 [('A.qkv_proj', 'Machete'), ('B', 'Acme'), ('C', 'Machete')]
== 5. 契约：登记的候选逐个和参考比，相对平均误差要小于 0.04 ==
CutlassW4A8  3.2e-07 通过
Machete      3.2e-07 通过
Acme         4.9e-01 不通过
Marlin       3.2e-07 通过
TritonW4A16  3.2e-07 通过
```

第 4 段里，改造后的 B 层已经选中 Acme，启动没有任何异常：选择协议只管「谁来算」，管不了「算得对不对」。第 5 段才把它抓出来，靠的是契约：

```python title="one_point_refactor.py：每个登记的候选都和参考比"
def verify(self, k=512, n=128, batch=4):
    """每个登记的候选都和同一份参考比。新登记的不用改这里。"""
    g = torch.Generator().manual_seed(0)
    q = torch.randint(-8, 8, (n, k), generator=g).float()
    scale = torch.rand(n, k // GROUP, generator=g) * 0.01 + 0.001
    x = torch.randn(batch, k, generator=g)
    want = self.contract.reference(x, q, scale)
    for c in self.candidates:
        err = self.contract.judge(c.run(x, q, scale), want)
        yield c.name, err, err < self.contract.limit
```

`verify` 遍历的就是登记过的候选，插件登记完，不改测试就多出一行。误差 0.49，远超 0.04 的上限。

这个例子也标出了主张的边界：四个树内候选在 CPU 上是同一段代码代替的，只能说明协议走得通，说明不了真实 kernel 的精度和启动耗时。

## 十、这套主张站不住的地方

> **这套主张最可能在哪里重蹈 vLLM IR 的覆辙，还有哪些问题它没有解决？[^q7]**

### 1. 选择协议本身就是一层新抽象

第三章从 IR 的弃用里得到两条限制：不改变调用路径，不引入中间表示和 pass。选择协议守住了这两条：模型代码调层、层调 kernel 的路径不变，协议只规定候选回答问题时返回什么、选择方把结果记到哪。

但这个区别没有看上去那么牢：

- 要让九张线性层的表、九个 MoE oracle 和 attention 的选择器用同一种记录，最省事的做法是抽一个公共的选择循环，各处都调它；
- 到这一步，它就是一段所有选择都要经过的公共代码，离「一层」只差一个名字。

它会不会像 IR 那样长出自己的配置项、测试目录和 CI 步骤，本文给不出保证。BadrBasowid 说的也是这个方向：只要一个算子有多个实现而又想自动选，包装层就会重新长出来。

### 2. 协议管的选择点，可能正在变少

WoosukKwon 反对保留 IR 优先级参数的理由是：新模型里小算子不再单独执行，针对它们的开关只会让用户困惑。同样的话可以原样用在选择协议上。头部模型绕开选择点之后，协议覆盖的是长尾一轨；而长尾一轨的去向是 Transformers 建模后端加一套还只有两个层的硬件无关实现。为一条正在重建的路径设计统一协议，时机未必对。

需要在多个候选之间排序的选择点，也比第五章设想的少：

![选择协议对哪些选择点真有用](/img/in-post/an-ideal-operator-selection-layer-reach.svg)

能带来实际变化的只有前两行，主张三的收益比它的形式看上去要窄。

### 3. 头部模型的契约没有执行机制

主张五说头部模型不可以绕开契约，但没有说谁来挡。RFC #42770 给的目录结构里每个模型自带 `tests/`，意思是各模型各管各的；一个模型专属的融合算子不交参考语义，现在没有任何检查会失败。要让这条主张有约束力，得有一条准入规则（[《算子的准入与生命周期》](/operator-admission-and-lifecycle.html)讲的那一类关口），而上游把模型目录分开的目的之一，正是让各家可以不受公共规则牵制、快速迭代。

### 4. 迁移成本没有估算

本文没有数过把现有的能力声明、日志、覆盖入口改成统一形状要动多少文件，也没有估过树外插件的迁移量。能确定的只有量级不小：线性层九张表、MoE 九个 oracle、attention 在各平台上各一种写法，`--linear-backend`、`--attention-backend`、`--moe-backend`、`--gdn-prefill-backend`、`--mamba-backend` 这些已经发布的参数还受弃用政策约束，不能直接换掉。

### 5. 没有在 vLLM 里实现和测量

第九章的脚本只在 CPU 上走通了一张简化的表。选择记录、每步的计数、有序名单的覆盖入口，vLLM 里都没有。「最多 896 次 `can_implement`」是按候选数算的上限，耗时没有测过；每步计数在热路径上的开销没有数据。

### 6. 上游在两个方向上同时走

从 2026-05 到 2026-12，跨越各类算子的公共抽象一直在减少：

- RFC #42770 把融合和分派写回模型代码；
- PR #63371 开始拆 vLLM IR，尽管它在四个条件上得分最高，讨论里也不止一人愿意保留它；
- RFC #44219 另起一套隔离的层，而不是把两头的需求收进同一套机制。

「长期的扩展机制该是哪一个」提出后没有形成结论，两份 RFC 的 issue 一个因长期无人回复被自动关闭，一个被标为 stale。

同一时期，**一类算子内部**的公共抽象却在增加，而且长得和选择协议很像：

| 在哪 | 已经有的 | 还没做的 |
|---|---|---|
| MoE 层：`fused_moe/oracle/base.py` 的 `MoEKernelOracle`（[#37753](https://github.com/vllm-project/vllm/issues/37753)，仍开着） | `try_backend` 返回选中的类和前面每个候选的拒绝理由<br/>插件的候选全被拒时，warning 里列出每个的理由 | 多数方法还由各个文件自己实现；树外入口只有 FP8 打开了 |
| 线性层：`kernels/linear/base.py` 的 `LinearKernelOracle`（[#65978](https://github.com/vllm-project/vllm/issues/65978)，仍开着） | 一个只有一个方法的公共类 | 源码里的 TODO：照 MoE 的 `oracle/base.py` 扩展，去掉各处重复的选择代码 |

Table: 上游正在一类算子内部抽取的公共选择代码（vLLM v0.35.0）

两边合起来看，社区不愿意再加一层横跨所有算子的抽象，但愿意在一类算子内部消除重复。本文的主张要成立，只能走后一条路：不新增机制，在现有代码被修改时顺手对齐。

## 十一、落地第一步

照上一章的结论，先做的事要满足三条：不加命令行参数，不改调用路径，落在上游已经开着的 issue 上。满足的有三处：

| 顺序 | 改什么 | 落在哪 | 改完怎样验证 |
|---|---|---|---|
| ① | 线性层的选择循环改成 MoE `try_backend` 的返回形状：选中的类，加前面每个候选的理由 | `LinearKernelOracle`，[#65978](https://github.com/vllm-project/vllm/issues/65978) | 给 `qkv_proj` 的配置，返回 Machete 和 CutlassW4A8 的那条理由 |
| ② | 线性层选中时把理由一起打出来，和 attention 看齐；再把理由加进 info 级的汇总表 | `choose_mp_linear_kernel` 里已有的那行 debug，然后是 `log_layer_backends` | 启动后能看到 Machete，以及 CutlassW4A8 为什么被跳过 |
| ③ | 其余 MoE oracle 照 FP8 打开树外入口 | `MoEKernelOracle.oot_backend`，[#37753](https://github.com/vllm-project/vllm/issues/37753) | 插件登记一个 NVFP4 的专家类，配置合格时被选中 |

Table: 落地第一步的三处改动（建议，上游没有这样的 PR）

②的前一半只动一行。选了谁已经进了汇总表，缺的是理由；而 `choose_mp_linear_kernel` 已经把理由攒在 `failure_reasons` 里，只是返回时丢掉了：

```python title="choose_mp_linear_kernel 的一处改法（示意，不是 vLLM 的代码）"
if can_implement:
    logger.debug_once(
        "Using %s for mixed-precision linear, skipped: %s",
        kernel.__name__, "; ".join(failure_reasons) or "none",
    )
    return kernel
```

`debug_once` 对同样的内容只打一次，32 层选得一样就只有一行。后一半等①做完，每层手里有了理由，汇总表才有东西可加。

**先不做的**，以及要等什么：

- **有序名单**：要加新的命令行参数，和已发布的 `--linear-backend` 怎样共存要先定；
- **登记时写明位置**：给 `register_linear_kernel` 加一个可选的 `before`，默认仍是表尾，不影响现有插件；但两个插件抢同一个位置时谁赢，要先有规则；
- **契约**：先在一个算子上做。`rms_norm` 最合适，参考实现和容忍度表都现成，而且 IR 删掉之后这张表本来就要搬家；
- **每步计数**：要先在 GPU 上测出它在热路径上的开销。

## 十二、本文小结

1. **回答开篇的问题**：不统一的是做决定的时间点；统一的是契约、选择协议、树外登记三项。头部模型可以绕开选择点直接调用 kernel，但不该绕开契约。
2. **现状里的差异分两类**。必然的：时间点由实现绑了什么决定，并带出有没有兜底、能力检查拆不拆、候选要不要常驻、用日志还是计数观测四项差异。偶然的：能力声明返回什么、覆盖入口放在哪、结果记在哪、成功时留不留拒绝理由、做不了时报错还是退回，时间点相同的几套机制在这些事上也各写各的。
3. **时间点不该统一**（主张一）。一套机制管不了三种时间点；同时绑两种东西的 MoE 层拆成两个选择点是如实的写法，LoRA、线性注意力与 SSM、通信与 GEMM 的重叠也是这样拆的。
4. **IR 为什么被撤**：它换来接口逐字相同、登记了就进比对、部署者能排顺序；付出的是调用路径多一层、一批 pass 和 9 个跟着它写的融合文件。被选的小算子融进别的算子以后，收益没了，成本还在。由此得到两条限制：不改变调用路径，不引入新的中间表示和 pass。
5. **契约应当跟着算子走**（主张二）。每类算子都已经有参考语义，但只有 IR 的 5 个算子把容忍度按数据类型写成了表，别处是测试文件里的字面量。
6. **选择协议统一的是接口形状**（主张三）。候选带理由地声明能力，选择方返回一条包含拒绝理由的记录，记录进同一处，覆盖入口是按选择点命名的有序名单加禁用名单。各选择点仍在自己的时间点调用，每步的选择只计数。
7. **树外登记收成三种**（主张四）。v0.35.0 有十三个入口、四种形式，各有缺口。往选择点加候选应当是同一个写法，登记时写明位置。交付方式不纳入统一，名字与 schema 不随交付方式变。
8. **分轨分的是决定权**（主张五）。头部模型在调用点直接决定，长尾模型经过选择点；两轨共用 kernel（PyTorch 算子这一层）和契约。v0.35.0 里 20 个模型已有 37 个厂商子目录。
9. **一张表改完的样子**：默认的选择不变；部署者能先用 Marlin 又留着 Machete；插件能排到用得上的位置；算错的插件实现由契约抓出来，选择协议自己发现不了。
10. **弱点与第一步**：协议容易长成新的一层，它覆盖的长尾一轨正在重建，头部模型的契约没有执行机制，迁移成本和热路径开销没有数据。上游在减少跨算子的抽象，同时在 MoE 和线性层内部抽公共类，所以第一步是把线性层的拒绝理由留下来、加进已有的 info 级汇总表、把 MoE 其余 oracle 的树外入口打开。

**对照清单**（设计一个引擎或一个硬件插件的算子层时逐条核对）：

1. 列出每个要选实现的地方，写下它绑了什么。绑两种东西的拆成两处。
2. 每一处的时间点和它绑的东西对得上吗？绑持久布局的有没有被放到每步，绑本步属性的有没有被提前到构造时。
3. 每个算子有没有一份能直接运行的参考语义，写在哪个文件。
4. 容忍度或判定方式是不是和参考语义写在一处，测试里有没有手抄的数。
5. 新登记一个实现，不改测试文件能不能进入和参考的比对。
6. 每个候选拒绝一个请求时，是不是返回了一条理由。
7. 一次性的选择成功以后，能不能在默认日志级别下查到选了谁、排在它前面的为什么没选上。
8. 每步的选择有没有计数；开了 CUDA Graph 时，每个捕获尺寸选了谁有没有记录。
9. 部署者换实现的入口是不是同一种写法，写错名字会不会报错。
10. 树外插件往每个选择点加候选的写法是不是同一个，有没有哪个选择点进不去。

## 十三、自测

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

6. 头部模型在模型代码里直接调用融合 kernel。按主张五，它绕开了三项底座里的哪两项，没有绕开哪一项？v0.35.0 里有什么迹象说明没有绕开的那一项还没有落实？

   <details markdown="1"><summary>答案</summary>
   绕开了选择协议和树外登记，没有绕开契约。迹象：`tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 把 `atol` 1e-3、`rtol` 1e-3（fp16）或 1.6e-2（bf16）写成字面量，数值和 `vllm/ir/tolerances.py` 默认表里对应的两行相同，却没有引用那张表；那张表在 v0.35.0 里只被 `vllm/ir/op.py` 直接引用。
   </details>

7. LoRA 每步重建编号表，GDN 层在混合 batch 里每步选 decode kernel。按主张三的「每步的选择只计数」，两者都要按（选择点，输入分桶，候选）计数吗？

   <details markdown="1"><summary>答案</summary>
   只有 GDN 的 decode kernel 要。它每步在 packed decode、`fused_sigmoid_gating_delta_rule_update`、带草稿 token 的 CUDA kernel 之间选，几个 kernel 读写同一份状态槽位，是在候选之间选；混合 batch 不整图回放，选择每步真的执行，计数数到的是执行次数。LoRA 的编号表换的是数据，kernel 在一个平台上只有一种，不是选择点；要记的只有启动时选了哪个 wrapper，那条 info 日志已经有了。
   </details>

8. 第九章的例子里，部署者想先用 Marlin。为什么改造前 C 层会启动报错，改造后不会？插件的 Acme 算错了，选择记录里看得出来吗？

   <details markdown="1"><summary>答案</summary>
   C 层的输入维 4160 不是 128 的倍数，Marlin 接不了，四个候选里只有 Machete 能接。改造前要让 Marlin 先被选中只能禁掉 Machete，C 层就没有实现可用；改造后 `order=["Marlin"]` 只把 Marlin 排到前面，Machete 还在后面。看不出来：记录只写选中了谁、谁为什么被拒，Acme 如实说自己能接这个形状，错在算出来的数。要靠契约，把每个登记的候选和参考实现比。
   </details>

## 十四、附录

查资料时用，顺着读可以跳过。

### 1. 十一套机制的写法

| 机制 | 候选怎样登记 | 能力声明的形式 | 部署者的覆盖入口 | 选中了谁，在哪一级日志 |
|---|---|---|---|---|
| `CustomOp` | 层类上的 `forward_*` 方法 | 没有：看类里有没有这个平台的方法 | `CompilationConfig` 的 `custom_ops` | debug |
| vLLM IR（已弃用） | `register_impl` 登记在算子名下 | `supported` 是一个布尔值<br/>`supports_args` 是返回布尔值的函数<br/>都不带理由 | `--ir-op-priority`，可写完整顺序 | info：最终的优先级表 |
| 低比特线性层 | 源码里的九张列表 | `is_supported` 与 `can_implement`，各返回（能否，理由） | `--linear-backend` 过滤<br/>环境变量 `VLLM_DISABLED_KERNELS` 删候选 | info：汇总表，带层名<br/>debug：每种 kernel 一行 |
| LoRA | 没有表：平台类的 `get_punica_wrapper()` 返回一个 wrapper 的全限定名 | 没有：一个平台一种实现 | 只在 XPU 上有：环境变量 `XPU_USE_TRITON_KERNEL=1` 或 `VLLM_BATCH_INVARIANT=1` 改用 GPU 的 wrapper | info：`Using PunicaWrapperGPU.`；分块配置的来源是 info 或 warning |
| attention 后端 | `AttentionBackendEnum` 的成员 | `validate_configuration`，返回理由的列表，空表示合格 | `--attention-backend`，只能指定一个 | info：汇总表<br/>debug：每个被拒后端的理由 |
| 线性注意力与 SSM | 后端：`MambaAttentionBackendEnum`，与层类的 `mamba_type` 一对一<br/>kernel：写在层的构造函数里 | 后端：没有，只在开了 `VLLM_BATCH_INVARIANT` 时查一次<br/>GDN prefill：`_resolve_gdn_prefill_backend` 只返回选中的名字<br/>带草稿 token 的 GDN decode：`_fused_gdn_decode_unsupported_reason` 返回一条理由或 `None`<br/>Mamba2：`MambaConfig.validate_prefill_backend` 不满足就抛 `ValueError` | 后端：没有入口<br/>`--gdn-prefill-backend`，存进 `VllmConfig.additional_config`<br/>`--mamba-backend`、`--mamba-prefill-backend`，在 `MambaConfig` 里<br/>decode 侧只有环境变量 `VLLM_GDN_DECODE_KERNEL`、`VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` | info：GDN prefill、Mamba2 单步各一行；某一步走了哪个 decode kernel 不记录 |
| MoE 层 | `fused_moe/oracle/` 下九个文件里的枚举与排表函数（[oracle](# "tip: vLLM 的 MoE 层里按量化格式分的选择函数：排出候选顺序，逐个问专家类能不能做，返回第一个答应的。")） | `is_supported_config`，返回（能否，理由） | `--moe-backend`，只能指定一个<br/>环境变量 `VLLM_TUNED_CONFIG_FOLDER` 换调优文件 | info：汇总表，另有一行通信段的类名<br/>debug：每个被拒的理由 |
| all-reduce | `CudaCommunicator.__init__` 里逐个构造 | 属性 `disabled`<br/>方法 `should_*`，返回布尔值 | 一组环境变量<br/>`disable_custom_all_reduce` | info：可用的候选列表；某一次走了谁不记录 |
| 通信与 GEMM 的重叠 | 没有表：模型的前向里在融合 kernel 与「GEMM + `sp_reduce_scatter`」之间二选一 | `maybe_init_gemm_rs_ar`、`can_run`、`should_run` 都返回布尔值；启动时不能用的理由只在 warning 里 | 环境变量 `VLLM_ENABLE_GEMM_RS`（默认关）、`VLLM_KIMI_K3_GEMM_AR`，只能整体开关 | info：`GEMM-RS is enabled.`；某一次融没融不记录 |
| 采样 | 没有表：model runner 里 `Sampler` 与 `RejectionSampler` 二选一，`Sampler.sample` 里再分两条路 | 调用方统一判断：`GPUModelRunner.sample` 看有没有草稿 token，`fused_sampler_eligible` 看四个排除条件 | 环境变量 `VLLM_USE_FLASHINFER_SAMPLER`<br/>走不走拒绝采样不能覆盖，`rejection_sample_method` 只选验证方法 | info 或 warning：启动探测；某一步走了哪条不记录 |
| 融合 pass | `PassConfig` 的开关决定加入哪些 pass | 模式能否匹配<br/>`is_applicable_for_range` | `--compilation-config` 里的 `pass_config` | debug：每个 pass 匹配了多少处 |

Table: 十一套选择机制在四件事上的写法（vLLM v0.35.0）

**能力声明的形式**：融合 pass 靠模式匹配，这是它绑图的形状决定的。其余十套有五种形式：

- 返回（能否，理由）的二元组：线性层、MoE；
- 返回理由列表：attention；
- 返回布尔值：IR、all-reduce、通信与 GEMM 的重叠；
- 调用方判断：采样；
- 没有声明：`CustomOp`、LoRA。

线性注意力与 SSM 不在其中任何一种：它的检查写在层的构造函数里，不在 kernel 旁边，一套机制里混着「只返回选中的名字」「返回一条理由或 `None`」「直接抛错」三种写法。检查要不要拆成启动时和每次调用两半是有理由的；返回值带不带理由、理由用什么类型装，没有理由。

每一格的出处是[《多实现的选择与回退》附录的「按机制查」](/multiple-implementations-selection-and-fallback.html#1-按机制查)，以及《算子开发》讲这一类算子的那一篇（[《LoRA》的「v0.35.0 里的选择点」](/lora-operators.html#2-v0350-里的选择点)、[《线性注意力与 SSM》的「两层选择」](/linear-attention-and-ssm-prefill-and-decode-kernels.html#1-两层选择层类定后端层里再选-kernel)、[《通信算子》的「打开，以及接一种新的融合 kernel」](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel)、[《采样算子》的「每步怎样选中它」](/sampling-operators.html#4-每步怎样选中它)等）。

### 2. 绑的东西与做决定的时间点

| 绑什么 | 什么时候定 | v0.35.0 里的选择点 | 为什么挪不动 |
|---|---|---|---|
| 各实现互不兼容的持久布局 | 最晚在构造或加载时，只定一次 | 低比特线性层的 kernel<br/>attention 后端<br/>MoE 的专家实现 | 选中之后权重被重排成这个 kernel 的布局，KV cache 按这个后端的要求分配；换实现要重排或重新分配 |
| 层类型 | 构造层时，随层类一起定 | 线性注意力与 SSM 的后端 | 层类用 `mamba_type` 说自己是哪一种，模型结构一定，后端就定了 |
| 一块常驻的缓冲区 | 启动时，只定一次 | 通信与 GEMM 的重叠：`GemmRsAr` 走 RS 还是 AR 模式 | `partial` 是按 `max_num_batched_tokens` 建的一块对称内存，一个 worker 进程只建一份，只绑一种模式 |
| 本步属性 | 最早到调用时 | all-reduce<br/>通信与 GEMM 的重叠：用不用融合 kernel<br/>采样：普通采样还是拒绝采样，融合还是分步<br/>MoE 的分块参数<br/>LoRA 的编号表<br/>线性注意力与 SSM 的 decode kernel | 消息多大、这一步有多少 token、这一批里有没有带 seed 或带草稿 token 的请求、每个 token 挂哪个 adapter、batch 里是纯 decode 还是混着 prefill，调用之前不知道 |
| 图的形状 | 编译时 | 融合 pass | 模式要在图上匹配，有图的时候才能定 |
| 什么都不绑 | 哪个时间点都行 | `CustomOp`<br/>vLLM IR<br/>LoRA 的 `PunicaWrapper` | 输出只由这一次的输入决定；LoRA 的 wrapper 一个平台只有一种，选的只是平台 |

Table: 绑的东西与做决定的时间点（vLLM v0.35.0，依据《多实现的选择与回退》的附录）

### 3. 插件入口的完整清单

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

出处：[《低比特线性层》的「登记，并让它被选中」](/low-bit-linear-layer-operators.html#4-登记并让它被选中)、[《attention 后端与 KV cache（下）》的「登记」](/attention-backends-selection-and-integration.html#1-登记attentionbackendenum-与-register_backend)、[《MoE 层（下）——选择、调参与接入》的「不改 vLLM 仓库：三个插件入口」](/moe-layer-operators-selection-and-integration.html#5-不改-vllm-仓库三个插件入口)、[《通信算子——all-reduce 及其与计算的重叠》的「不改 vLLM 仓库：换掉整个 communicator」](/communication-operators-all-reduce-and-overlap.html#3-不改-vllm-仓库换掉整个-communicator)与[「要改的四处」](/sampling-operators.html#1-要改的四处)、[《LoRA》的「加一种 LoRA kernel」](/lora-operators.html#6-加一种-lora-kernel)、[《线性注意力与 SSM》的「加一种新的这类层要实现什么」](/linear-attention-and-ssm-state-and-integration.html#5-加一种新的这类层要实现什么)、[《通信算子》的「打开，以及接一种新的融合 kernel」](/communication-operators-all-reduce-and-overlap.html#5-打开以及接一种新的融合-kernel)、[《多实现的选择与回退》的「PluggableLayer 与按硬件分开的模型目录」](/multiple-implementations-selection-and-fallback.html#3-pluggablelayer-与按硬件分开的模型目录)，其余几行对着 v0.35.0 的 `vllm/platforms/interface.py`、`vllm/model_executor/hw_agnostic/custom_op.py` 和 `docs/design/plugin_system.md`。已弃用的 IR 另有一组入口（`import_ir_kernels`、`register_impl`、`get_default_ir_op_priority`），不计在内。

### 4. 各类算子的契约现在写在哪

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

出处：[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「测试与验收」](/operator-integration-pytorch-and-vllm.html#六测试与验收)、[《低比特线性层》的「容忍度」](/low-bit-linear-layer-operators.html#2-容忍度)、[《LoRA》的「和谁比、容忍度」](/lora-operators.html#2-和谁比容忍度)、[《线性注意力与 SSM》的「和逐 token 递推比」](/linear-attention-and-ssm-state-and-integration.html#1-和逐-token-递推比)、[《attention 后端与 KV cache（下）》的「正确性：和连续历史上的参考实现比」](/attention-backends-selection-and-integration.html#1-正确性和连续历史上的参考实现比)、[《MoE 层（下）——选择、调参与接入》的「差多少算对」](/moe-layer-operators-selection-and-integration.html#2-差多少算对)、[《通信算子——all-reduce 及其与计算的重叠》的「和谁比，差多少算对」](/communication-operators-all-reduce-and-overlap.html#1-和谁比差多少算对)与[「测试怎么写」](/sampling-operators.html#3-测试怎么写)。

### 5. 选择协议各个零件的先例

| 零件 | 已有的写法 |
|---|---|
| 候选带着理由回答能不能做 | 线性层的 `is_supported`、`can_implement` 和 MoE 的 `is_supported_config` 返回（能否，理由）<br/>attention 的 `validate_configuration` 返回理由列表 |
| 平台检查与请求检查分开 | all-reduce 的 `disabled` 与 `should_*`<br/>IR 的 `supported` 与 `supports_args`<br/>通信与 GEMM 的重叠：启动、构造、每次调用三级 |
| 成功时也保留拒绝理由 | CUDA 上的 `get_attn_backend_cls` 全部求值，debug 日志列出每个被拒后端的理由<br/>NVFP4 选到模拟实现时的 warning 列出前面每个候选的理由 |
| 选中的结果汇总在一处 | `log_layer_backends` 在 info 级打的汇总表：层的种类、个数、选中的类名、层名；只收 attention、线性层、MoE |
| 记下部署者要的和实际选的 | GDN prefill 的 info 日志 `Using %s GDN prefill kernel (requested=%s, head_k_dim=%s).` |
| 部署者写完整顺序 | 已弃用的 `--ir-op-priority` |
| 选择的输入进编译缓存键 | `envs.compile_factors()` 与 `VllmConfig.compile_factors()` |

Table: 选择协议的各个零件在 v0.35.0 里的先例

### 6. 把层接到各平台实现上的四套壳

| 壳 | v0.35.0 里的数量 | 做什么 | 现在的状态 |
|---|---|---|---|
| `CustomOp` | 46 个子类 | 一个平台一个 `forward_*` 方法，构造层时选一个 | 在用；RFC #42770 说它留给已有的模型 |
| vLLM IR | 5 个算子 | 参考实现加优先级表，可推迟到编译时选 | 已弃用，计划迁回 `CustomOp` 分发后删除 |
| `PluggableLayer` | 20 处 `@PluggableLayer.register` | 层实例化时把整个类换成插件登记的 | 在用 |
| `vllm/model_executor/hw_agnostic/` 下的另一个 `CustomOp` | 2 个子类（`RMSNorm`、`SiluAndMul`） | 同名的基类，带自己的一张树外注册表；`VLLM_USE_HW_AGNOSTIC=1` 时 [Transformers 建模后端](# "tip: vLLM 加载模型的一条路径：不用 vLLM 自己重写的模型文件，直接复用 Hugging Face Transformers 里的模型定义。")从这里取层 | 在建 |

Table: 把层接到各平台实现上的四套壳（vLLM v0.35.0）

**说明**：

- 数量的出处是[《算子接入——把 kernel 接进 PyTorch 和 vLLM》的「注册、构造时选方法、调用」](/operator-integration-pytorch-and-vllm.html#2-注册构造时选方法调用)和[《多实现的选择与回退》的「PluggableLayer 与按硬件分开的模型目录」](/multiple-implementations-selection-and-fallback.html#3-pluggablelayer-与按硬件分开的模型目录)；
- 四套壳并存，一部分是过渡期的状态：H100 上不开编译时，一次 RMSNorm 调用要穿过 `CustomOp` 选方法、IR 选实现、PyTorch Dispatcher 选设备上的 kernel 三层，中间那层正在被拆掉；
- 另一部分是有意的隔离。第四套壳来自 [RFC #44219](https://github.com/vllm-project/vllm/issues/44219)，它要求硬件无关的模型定义不影响硬件专属的模型定义，所以另起了一套基类和注册表；
- 隔离的代价落在[树外](# "tip: out-of-tree，简称 OOT，指不在 vLLM 主仓库里、以插件形式提供的硬件平台，例如昇腾的 vllm-ascend、Intel Gaudi 的 vllm-gaudi。")插件上。两张注册表都用类名作键，互不相通：插件给树内的 `RMSNorm` 登记的替换类，在硬件无关的路径上不会被用到。`hw_agnostic/custom_op.py` 的 `_class_to_instantiate` 遇到这种情况只打一条警告，文档字符串写的是这个替换类「would never be used」。

[^q0]: 分两类。必然的差异是做决定的时间点：绑持久布局的（低比特线性层的 kernel、attention 后端、MoE 的专家实现）最晚在构造或加载时定且只定一次，线性注意力与 SSM 的后端随层类型定，绑本步属性的（all-reduce、通信与 GEMM 的重叠、采样、MoE 的分块参数、LoRA 的编号表、SSM 的 decode kernel）最早到调用时才能定，绑图的形状的融合 pass 在编译时定，什么都不绑的（`CustomOp`、vLLM IR、LoRA 的 wrapper）任选；由时间点带出的四项差异也有理由：有没有兜底、能力检查拆不拆开、没选中的候选要不要常驻、用日志还是计数观测。偶然的差异是同一件事的不同写法：候选怎样登记，能力声明的五种形式（SSM 一套里还混着三种），覆盖入口分布在五个配置类、`additional_config` 和环境变量里，选中的结果有的进 info 级的汇总表（线性层、attention、MoE），有的各打一行，有的只在 debug，线性层成功时丢弃拒绝理由而 attention 保留，GDN 指定的 kernel 不满足时告警退回而 Mamba2 报错。详见[第二章](#二现状里的差异必然的与偶然的)。

[^q1]: 本文的主张是三项统一。不统一做决定的时间点：选择点的个数由绑的东西决定，同时绑两种东西的拆成两处（[第二章](#5-一套机制管不了三种时间点)）。统一三项底座：契约（每个算子一份参考语义和判定方式，登记的实现自动进入比对，[第四章](#四该统一的底座之一契约)）；选择协议（候选带理由地声明能力，选择方返回含拒绝理由的记录并记到同一处，覆盖入口是按选择点命名的有序名单加禁用名单，[第五章](#五该统一的底座之二选择协议)）；树外登记（加候选、换整个类、换整个模型三种扩展点，[第六章](#六该统一的底座之三树外登记)）。交付方式不统一。头部模型可以绕开选择点，但和长尾模型共用 kernel 与契约测试（[第七章](#七头部模型与长尾模型分轨)）。这些是设计主张，vLLM v0.35.0 里没有实现，弱点见[第十章](#十这套主张站不住的地方)。

[^q2]: 有理由的是时间点和它带出的四项后果：绑持久布局的三套没有兜底，是因为通用布局慢（解量化兜底的权重访存约为原生 kernel 的 8.8 倍）；all-reduce 把能力检查拆成启动时和每次调用两半，是因为检查在热路径上；每步才定的候选要常驻，是因为启动时不知道之后的输入；每步的选择不能靠日志观测。没有理由的是：能力声明有五种形式（二元组、理由列表、布尔值、调用方判断、没有声明），线性注意力与 SSM 把检查写在层里、一套里混着三种；覆盖入口分在 `KernelConfig`、`AttentionConfig`、`MambaConfig`、`CompilationConfig`、`ParallelConfig` 五个配置类、`VllmConfig.additional_config` 和环境变量里，能写完整顺序的只有已弃用的 IR；线性层、attention、MoE 专家实现的选中结果进同一张 info 级的汇总表，LoRA 的 wrapper、GDN prefill 的 kernel 各打一行 info，`CustomOp` 只有 debug；同是构造时选一次，线性层成功时丢弃拒绝理由，attention 把它们打在 debug 日志里；同是共用状态、有 Triton 兜底的 SSM kernel，GDN 指定的不满足时告警退回，Mamba2 报错。详见[第二章](#二现状里的差异必然的与偶然的)。

[^q3]: vLLM IR 给每个算子一份原语写的参考实现，让各家实现登记在算子名下并声明能力，用一张按平台给默认值、部署者可写完整顺序的优先级表来选，开编译时可以推迟到图上再选；登记的实现自动进入测试比对。代价是调用路径多一层（一次 RMSNorm 调用经过 `CustomOp`、IR、PyTorch Dispatcher 三层选择）、多出三个 IR 自己的 pass 文件、`passes/fusion/` 下 9 个文件（8 个融合 pass 加辅助的 `matcher_utils.py`）和编译缓存键都依赖它，而从 v0.28.0 到 v0.35.0 只从 2 个算子迁到 5 个。上游的理由在 RFC #42770：抽象和编译 pass 让代码不透明、难优化；融合写进模型代码之后，被选的小算子在新模型里几乎不再单独执行，融合的组合又一直在变。详见[第三章](#三ir-为什么被撤)。

[^q4]: 四个环节的形状。① 候选声明能力：平台检查与请求检查分开，不合格必须带理由；② 选择方返回一条选择记录：选中的候选、排在它前面的每个候选和理由、部署者的哪项配置改变了结果；③ 记录的去处：一次性的选择在启动时每个选择点一条 INFO 摘要、明细可查，每步的选择按（选择点，输入分桶，候选）计数；④ 覆盖入口：按选择点的名字给有序名单和禁用名单，名字校验。不统一的是什么时候选、请求里装什么、全被拒时怎么办。这是主张，v0.35.0 里只有各个零件的先例。详见[第五章](#五该统一的底座之二选择协议)。

[^q5]: 按本文的主张，还要共用两项：kernel（作为有名字、有 schema 的 PyTorch 算子，头部模型直接调用，长尾模型把它当作选择点的候选）和契约测试（参考语义与判定方式）。分开的是谁来决定用哪个实现：头部模型由模型代码在调用点决定，长尾模型由选择点决定。事实一侧，v0.35.0 里按硬件分开的模型目录仍然取用 `vllm/model_executor/layers/` 下共用的层，但两头对这些层的要求相反（一头想放弃可编译，一头依赖编译），上游已经另起一套硬件无关的层，所以能稳定共用的层级是 PyTorch 算子，不是层。详见[第七章](#七头部模型与长尾模型分轨)。

[^q6]: 以低比特线性层的候选表为例。部署者能看到每一层选了谁、排在前面的为什么没选上；能先用 Marlin 又把 Machete 留作后备，不必禁掉它而让只有 Machete 能接的层启动报错；名字拼错时启动就报错。插件作者能写明排在谁前面，接住 Machete 接不了的层，而不是排在表尾、问不到。算错的插件实现由契约抓出来：登记的候选自动和同一份参考比，误差 0.49 超过 0.04 的上限。默认的选择前后不变。这是 CPU 上的简化示例，不代表真实 kernel 的精度和耗时。详见[第九章](#九一个选择点按主张改完)。

[^q7]: 最可能重蹈覆辙的是选择协议：它不改变调用路径、不引入中间表示和 pass，但落地时最省事的做法是抽一个公共的选择循环，那就成了所有选择都要经过的一段公共代码。没有解决的问题有五个：协议覆盖的长尾一轨正在重建，被选的小算子在新模型里越来越少单独出现，LoRA、线性注意力与 SSM 的后端、通信与 GEMM 的重叠这几类本来就没有候选表，协议真正改变的只有线性层、attention、MoE 和 SSM 层里的几处 kernel 选择；头部模型的契约测试没有执行机制；迁移成本没有估算；只有一个 CPU 上的示例，没有在 vLLM 里实现和测量；上游在减少跨越各类算子的公共抽象（融合写回模型代码、拆 vLLM IR、另起隔离的层），只在 MoE 和线性层内部抽公共的选择代码。详见[第十章](#十这套主张站不住的地方)。
