---
layout: post
title: AI-Infra 工程师学习地图：从后端工程师到基础设施贡献者
subtitle: A Learning Roadmap for AI Infrastructure Engineers
tags: [AI, AI-Infra, Roadmap]
catalog: true
updated: 2026-12-29
---


## 内容简介

这是一张给后端工程师——尤其是 Java、Go 等托管语言背景的工程师——转向 AI-Infra 方向的学习地图。它把这个方向需要的知识组织成十九个系列，说明每个系列解决什么问题、为什么放在那个位置、彼此之间如何依赖，以及按不同目标应该走哪条路径。

它是三张 AI 学习地图中的第二张（三张的总览与分工见[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)）：第一张[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)面向**造模型的人**，这一张面向**跑模型的人**（AI-Infra 工程师），第三张[《AI 应用工程师学习地图》](/ai-application-engineer-learning-roadmap.html)面向**用模型的人**。跑模型的人也要知道模型的结构，这部分由算法地图的《Transformer 原理与实现》与《现代 LLM 结构》两个系列讲，本地图把它们列为前置知识。三张地图有重叠的名词，分工在本文末尾的[「与算法工程师地图的关系」](#与算法工程师地图的关系)一节说明。

地图回答三个问题：

> **AI-Infra 由哪些层组成？每一层需要掌握什么？按什么顺序学？**

"AI-Infra"这个词覆盖的范围很宽，从 GPU 驱动到模型交付平台都算。但如果目标是**能够阅读、修改和贡献 PyTorch、vLLM、NCCL、Megatron 这类核心项目**，需要的知识是可以枚举的：

| 需要什么 | 具体是什么 |
|---|---|
| 两门语言 | Python 承担控制平面，C++ 承担执行平面 |
| 一个框架 | PyTorch：Tensor、Autograd、算子、编译器、分布式 |
| 一类模型 | Transformer / LLM：它在硬件上怎么花钱（算法地图的两个系列） |
| 一层 kernel | CUDA / Triton：写到硬件极限的能力 |
| 一层通信 | NCCL / RDMA：多卡多机协同的底座 |
| 两类引擎 | 训练框架与推理引擎 |
| 一类组合 | RL 后训练：把两类引擎放进同一个循环、同一组 GPU |
| 另一半推理 | 多模态与生成模型推理：理解类（VLM）在 LLM serving 上多一个编码段；生成类（扩散）是 compute-bound 的 serving，与 LLM serving 几乎每个答案都相反 |
| 另一半训练 | 多模态与生成模型训练：一个 batch 里装的是像素与帧，模型里挂着不训练的编码器，扩散训练每步还多抽一个时间步；数据管线、并行切分、评测都要跟着改 |
| 一层算子治理 | 引擎里几百个算子的分层、归属、多实现选择、数值契约、性能回归与交付 |
| 一层平台 | 集群与资源、模型服务、模型上线与运维 |
| 一段数据工程 | 训练样本怎样用 GPU 加工、怎样交给训练 |
| 一套诊断方法 | 训练或推理变慢时，怎样定位到是哪一层的问题 |
| 一套方法 | 如何进入并贡献一个百万行的开源项目 |

Table: AI-Infra 工程师需要的十四样东西

每个系列独立成篇、自成体系：读者可以从任何一个系列进入，不需要先读完前面的；理解一篇所需的前置知识就地讲清，要展开的内容用链接指向更靠前的系列。系列之间的依赖关系集中在这张地图里说明。


## 两张图：架构视图与学习路径

理解 AI-Infra 需要两张图：一张描述**系统怎么叠起来**，一张描述**人怎么进入这个系统**。前者是坐标系，后者是路径；两者的层不重合，混在一起是很多学习计划失败的原因。

### 第一张图：架构视图

AI-Infra 的**架构视图**如下。最下面两层是所有任务共用的底座：硬件，以及把硬件变成可分配资源的集群。底座之上有三列：中间的计算栈执行训练与推理，并对外提供模型服务；左边的数据平台存储和加工数据；右边的 MLOps / LLMOps 管理模型从实验到上线后运维的过程。

![AI-Infra 架构视图：共用底座之上的数据平台、计算栈与 MLOps / LLMOps](/img/in-post/ai-infra-learning-roadmap-architecture.svg)

**说明**：

- **计算栈是分层**：模型服务把请求交给推理引擎，引擎调用框架与算子库，框架与算子库调用 GPU 计算软件栈。它们都由下面的集群层启动。
- **驱动在底座，CUDA Runtime 在计算栈**：驱动装在宿主机上，CUDA Runtime 随镜像走，两者的版本要匹配。
- **数据平台也是分层**：数据集成把数据收进湖仓，计算引擎在湖仓上加工，最上面交付带版本的数据集。湖仓存储管的是表和元数据，文件本身放在底座的对象存储里。
- **MLOps / LLMOps 是流程**：每一格是一个步骤，它管理模型，但不在用户请求经过的路径上。
- **MaaS 属于模型服务**：它把模型包装成按用量计费的 API。有的 MaaS 自己运行推理引擎，有的（如 OpenRouter）只做统一接口、路由和计费，把请求转给别的供应商。

这张图描述的是**系统怎么叠起来**，它是理解这个领域的坐标系，但不是学习顺序。按它自下而上学，会先学 GPU 驱动和 device plugin，然后是 CUDA，然后才碰到 PyTorch——一个不知道 PyTorch 为什么需要 Caching Allocator 的人，学 CUDA 内存 API 时不知道该关心什么；一个没跑过分布式训练的人，学 gang scheduling 时不知道它在解决什么。

学习顺序应该跟着**问题出现的顺序**走：先有一个能运行的系统，再向下问它为什么这样运行，再向上问它如何被组织和交付。下面的地图就是这样组织的：它不是架构视图的翻版，而是一条从用户代码出发、逐步向下再向上的路径。

### 架构视图里看不见的东西

架构视图有一个特点：它只画**组件**，不画**人怎么进入组件**。有四样东西在架构图上没有独立的位置，却是从"会用这个栈"走向"能改这个栈"的分水岭：

| 架构图上没有的 | 为什么是分水岭 |
|---|---|
| 语言（Python、C++） | 每一层的源码都由它们写成，读不懂语言就读不懂任何一层 |
| 模型知识（Transformer / LLM） | 引擎和 kernel 的所有优化都以模型的算量和访存量为目标 |
| kernel 编程（CUDA / Triton） | 架构图把它藏在"GPU 计算软件栈"里，但它是高价值贡献最集中的地方 |
| 贡献方法 | 架构图描述系统，不描述如何参与建设系统 |

Table: 架构视图上没有独立位置的四样东西

语言、kernel 编程和贡献方法在本地图里各有系列（01、02、04、19）；模型知识由算法地图的两个系列讲，列为前置知识。


### 主线：一个训练任务和一个推理请求依次碰到的问题

训练任务和推理请求是 AI-Infra 的两种基本工作，都从一段 Python 代码开始。沿着它们往下追、再往外走，每一步碰到一个新问题，对应架构视图上的一块：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320, "nodeSpacing": 24, "rankSpacing": 28}}}%%
%% 图：AI-Infra 主线与支线：每个系列回答训练任务和推理请求碰到的一个问题
flowchart TB
    START["<b>一个训练任务 ｜ 一个推理请求</b><br/>都从一段 Python 代码开始"]
    subgraph G0["入门：语言"]
        direction TB
        S01["<b>01 Python</b><br/>控制平面怎样组织"]
        S02["<b>02 C++</b><br/>执行平面的源码怎样读"]
    end
    subgraph G1["计算栈：框架"]
        direction TB
        S03["<b>03 PyTorch</b><br/>一行代码怎样变成 kernel"]
        PRE["<b>前置知识：模型结构（算法地图）</b><br/>一步算多少、读多少、存多少"]
    end
    subgraph G2["计算栈：GPU 计算软件栈"]
        direction TB
        S04["<b>04 GPU Kernel</b><br/>kernel 怎样写到硬件极限"]
        S05["<b>05 ML 编译器（选修）</b><br/>kernel 怎样由编译器生成"]
        S06["<b>06 通信与互联</b><br/>数据怎样在卡间流动"]
    end
    subgraph G3["计算栈：引擎"]
        direction TB
        S07["<b>07 大规模训练</b><br/>围绕状态组织"]
        S08["<b>08 LLM 推理（vLLM）</b><br/>围绕请求组织"]
        S09["<b>09 RL 后训练</b><br/>训练与推理共用一组 GPU"]
        S11["<b>11 多模态与生成：训练</b><br/>负载换了，训练改哪些"]
        S10["<b>10 多模态与生成：推理</b><br/>负载换了，推理改哪些"]
        S07 ~~~ S11
        S08 ~~~ S10
    end
    subgraph G4["计算栈：算子库"]
        direction TB
        S12["<b>12 算子开发</b><br/>一个算子怎样接进引擎"]
        S13["<b>13 算子工程</b><br/>几百个算子怎样分层与交付"]
    end
    subgraph G5["底座：集群与资源"]
        direction TB
        S14["<b>14 集群与资源</b><br/>任务放到哪些卡上，坏了怎么办"]
    end
    subgraph G6["计算栈：模型服务"]
        direction TB
        S15["<b>15 模型服务</b><br/>引擎怎样变成对外的 API"]
    end
    subgraph W2["支线：MLOps / LLMOps"]
        direction TB
        S16["<b>16 模型上线与运维</b><br/>checkpoint 怎样变成线上版本"]
    end
    subgraph W1["支线：数据平台"]
        direction TB
        S17["<b>17 训练数据工程</b><br/>样本怎样用 GPU 加工并交给训练"]
    end
    subgraph X["横切：每一块都用得上的方法"]
        direction TB
        S18["<b>18 全栈性能诊断</b><br/>变慢了，是哪一层的问题"]
        S19["<b>19 开源贡献指南</b><br/>改好之后怎样合入上游"]
    end
    START --> G0 --> G1 --> G2 --> G3 --> G4 --> G5 --> G6
    G6 --> X
    G6 -.-> W2
    G3 -.-> W1

    classDef lang fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef core fill:#fff7e0,stroke:#c98a00,color:#222
    classDef opt fill:#f7f7f7,stroke:#aaa,stroke-dasharray:4 3,color:#444
    classDef base fill:#f0f0f0,stroke:#888,color:#222
    classDef ops fill:#eef8f0,stroke:#4d9a5c,color:#222
    classDef cross fill:#f6effa,stroke:#8e5bb5,color:#222
    class S01,S02,S17 lang
    class S03,S04,S06,S07,S08,S09,S10,S11,S12,S13,S15 core
    class S05,PRE opt
    class S14 base
    class S16 ops
    class S18,S19 cross
```

**说明**：

- **编号是阅读顺序，不是架构视图的上下顺序**：先会用框架，再往下看 kernel 与通信，然后往上看引擎。
- **两条支线只讲与计算栈直接相关的部分**：数据平台只讲用到 GPU 和训练框架的几步，MLOps / LLMOps 只讲 checkpoint 怎样上线、上线后怎样观测。

### 第二张图：学习路径

| 位置 | 架构视图上的块 | # | 系列 |
|---|---|---|---|
| 入门 | 图上没有：语言 | 01 | Python 在 AI-Infra：从语言机制到生产交付 |
| ^^ | ^^ | 02 | C++ 在 AI-Infra：从对象模型到算子扩展 |
| 主线 | 计算栈：框架与算子库 | 03 | PyTorch 深度实践：从 Tensor 到深度学习运行时 |
| 前置知识 | 图上没有：模型结构 | — | 算法地图的《Transformer 原理与实现》与《现代 LLM 结构》 |
| 主线 | 计算栈：GPU 计算软件栈 | 04 | GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention |
| 选修 | ^^ | 05 | ML 编译器内部：从 SSA、MLIR 到 Triton 编译器 |
| 主线 | ^^ | 06 | 通信与互联：从 NCCL 到 RDMA |
| ^^ | 计算栈：引擎 | 07 | 大规模训练工程：从并行策略到容错恢复 |
| ^^ | ^^ | 08 | 大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术 |
| ^^ | ^^ | 09 | RL 后训练基础设施：rollout 与训练如何共享一组 GPU |
| ^^ | ^^ | 10 | 多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成 |
| ^^ | ^^ | 11 | 多模态与生成模型的训练基础设施：从一个 batch 到一次训练 |
| ^^ | 计算栈：框架与算子库 | 12 | 算子开发：从一个 kernel 到接进训练与推理引擎 |
| ^^ | ^^ | 13 | 算子工程：从一个 kernel 到算子库生态 |
| ^^ | 底座：集群与资源、硬件 | 14 | 集群与资源：把一组 GPU 节点变成可调度、可维修的资源池 |
| ^^ | 计算栈：模型服务 | 15 | 模型服务：从引擎副本到按量计费的 API |
| 支线 | MLOps / LLMOps | 16 | 模型上线与运维：从 checkpoint 到线上版本和账单 |
| ^^ | 数据平台 | 17 | 训练数据工程：从一份网页快照到训练读到的样本 |
| 横切 | 图上没有：方法 | 18 | 全栈性能诊断：从现象追到根因 |
| ^^ | ^^ | 19 | AI-Infra 开源贡献指南 |

Table: Infra 地图的学习路径：每个系列在架构视图上的位置


## 逐个系列说明

顺序按编号，分组按架构视图上的块。

### 入门：语言

AI-Infra 的核心项目几乎都是同一个结构：**Python 外壳，C++ 内核**。

| 项目 | Python 层 | C++ 层 |
|---|---|---|
| PyTorch | `torch/` | `c10/` · `aten/` · `torch/csrc/` |
| vLLM | `vllm/` | `csrc/` |
| FlashAttention | `flash_attn/` | `csrc/` |
| Triton | `python/triton/` | `lib/` · `include/` |
| NCCL | — | `src/` |

Table: 核心项目的 Python 层与 C++ 层目录

Python 承担组织、调度、扩展、观测和交付——控制平面；C++ 和 CUDA 承担真正的计算——执行平面。两门语言都要会，但要会的不是语法，而是**这些项目实际使用的那个子集，以及它背后的机制**。

对 Java 背景的工程师，Python 的门槛在于它的动态性（一切都在运行时发生）；C++ 的门槛在于它的确定性（对象在哪里、活多久、谁负责释放，全部由程序员决定）。两者恰好在 Java 的两侧。

#### 01 Python 在 AI-Infra：从语言机制到生产交付

> **在 AI-Infra 系统里，Python 并不承担最重的计算，那它到底承担什么？为此需要掌握它的哪些机制？**

十八篇，分七个部分：语言机制与运行时 → 类型系统与数据契约 → 并发与异步 → 动态机制与插件架构 → 内存管理 → 测试与调试 → 工程化与交付。前六个部分解决"写对"，第七个部分解决"交付"。[算法地图](/ai-algorithm-engineer-learning-roadmap.html)的 L1 工具箱只讲 Python 的用法，想看语言机制与运行时的算法工程师可以读这里。

#### 02 C++ 在 AI-Infra：从对象模型到算子扩展

> **PyTorch 和 vLLM 的 C++ 源码里，这段代码为什么这样写？**

十七篇正文，按语言主题分成六段：语法与编译模型 → 对象与所有权 → 泛型、多态与静态注册 → 并发 → 与 Python 互操作 → 工具链。以 PyTorch 和 vLLM 的真实源码为教材，以 Java 为参照，练手项目 mini-c10 逐篇长成一个带 Dispatcher、能从 Python 调用的最小 Tensor 库。

### 计算栈：框架

框架把一段 Python 代码变成一串 kernel 调用，是用户代码与 GPU 之间的第一层，所以排在最前面：不理解框架，就不知道 kernel 在哪里被调用、显存由谁分配。

从用户代码到 GPU，不是只有 PyTorch 一条路：

- **JAX**：把 Python 函数交给 XLA 编译成整张图再执行，是 Google TPU 上的主流，MaxText 用它训练，vLLM 的 TPU 后端 `tpu-inference` 也把模型统一编译到 JAX 上执行。
- **自带运行时**：llama.cpp 用 C/C++ 写的 ggml 自己管张量和 kernel，完全不经过 PyTorch，常见于 CPU、Apple 芯片和端侧部署。
- **直接写 kernel**：CUDA、Triton 写的 kernel 可以不借助框架，从 Python 或 C++ 直接调用。

这张地图以 PyTorch 为主线，是因为 vLLM、SGLang、Megatron 这些主流的训练和推理引擎都建在它上面，连 TensorRT-LLM 现在也只保留了 PyTorch 后端。读懂 PyTorch，后面这些系列的源码才读得懂。

#### 03 PyTorch 深度实践：从 Tensor 到深度学习运行时

> **PyTorch 如何把张量计算表达成可求导、可扩展、可优化、可分布式执行的深度学习系统？**

十四篇：整体架构 → Tensor 与内存布局 → Autograd → nn.Module → 训练系统（上：DataLoader，下：Optimizer、混合精度与 checkpoint） → Dispatcher 与算子系统 → 扩展 PyTorch（上：自定义算子，下：接入新硬件） → 编译执行与图优化 → 性能优化与调试 → 分布式 PyTorch（上：DDP 与 FSDP2，下：TP、PP、CP、EP） → 工程体系。它是整张地图的枢纽：向下接 C++ 和 kernel，向上接训练框架和推理引擎，向旁接通信。算法地图 L1 讲 PyTorch 的"用"（五个对象、二十行训练循环、显存的账），本系列讲"改"（Dispatcher、Autograd 引擎、编译、分布式）。

#### 前置知识：模型结构（算法地图的两个系列）

> **Infra 工程师不训练模型，但必须知道自己在优化什么：模型每一步算多少、读多少、存多少？**

引擎和 kernel 的优化都以模型的算量和访存量为目标，所以读 04 与 08 之前要先读完这两个系列。它们讲的是模型结构，归在[算法地图](/ai-algorithm-engineer-learning-roadmap.html)，不占本地图的编号：

- [《Transformer 原理与实现：从论文到手搓 GPT-2》](/transformer-and-llm-structure-implementation-and-evolution.html)：一个 Transformer 怎样工作。读完之后，后面各系列提到的 attention、MLP、LayerNorm、KV cache 都能对应到具体的代码和张量形状。
- [《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)：今天的模型在哪些地方不同，每处改动让一步计算多算多少、多读多少、多存多少。其中[《前向的算量与访存量》](/transformer-flops-bytes-and-roofline.html)给出的 FLOPs、字节与 Roofline 是后面各系列共用的成本工具箱。

量化与 LoRA 在算法地图的[《高效推理与压缩》](/efficient-inference-and-compression-for-llms.html)与[《LoRA 专题》](/lora-for-sft-from-low-rank-hypothesis-to-serving.html)。训练侧的 tokenizer、scaling law、数据与配方在[《预训练：从 tokenizer 到训练配方》](/pretraining-from-tokenizer-to-training-recipe.html)。

### 计算栈：GPU 计算软件栈

框架调用的 kernel 和通信库都在这一块。kernel 决定单卡上一次计算有多快，通信库决定多卡之间搬数据有多快。

#### 04 GPU Kernel 工程：从 CUDA 执行模型到 FlashAttention

> **一个 kernel 为什么快、为什么慢，以及如何把它写到接近硬件极限？**

十二篇：GPU 硬件与 Roofline → CUDA 编程模型 → 访存合并与 elementwise → 共享内存与 reduction → GEMM 分块 → Tensor Core 与 CUTLASS → Triton → Attention kernel → 量化与融合 kernel → 剖析、测试与贡献 → Kernel DSL 的版图 → 昇腾 / Ascend C 独立对照。CUDA 与 Triton 两条路线在同一组 kernel 上并行推进；练手项目是一个 decoder layer 的 kernel 全集。

这是 AI-Infra 贡献者最稀缺的一层：vLLM、SGLang、FlashInfer、PyTorch 的高价值 PR 大多落在这里。

#### 05 ML 编译器内部：从 SSA、MLIR 到 Triton 编译器（选修）

十五篇加一篇总结。`torch.compile` 的用法与 Inductor 的工作方式在 03 中覆盖，Triton 的编译流水线在 04 中从用户视角覆盖——这对绝大多数 AI-Infra 工作已经足够。选修补的是这两篇下面的东西：编译器本身的机制（IR、SSA、pass、pattern rewrite、dialect conversion、数据流分析）与 Triton 编译器源码里这些机制怎样落地——从 Python AST 到 TTIR、AxisInfo、layout 系统与 Linear Layout、layout 优化与 Tensor Core 路径、软件流水、Hopper 与 Blackwell 的异步硬件路径、从 TritonGPU 到 LLVM 的下降、缓存与运行时、AMD 后端；然后是编译器开发者的工作台，最后用 TVM 的调度语言做对照。全部真实 IR 在一台没有 GPU 的 Mac 上用 `triton-opt` 与从源码构建的 Triton v3.8.0 跑出来。它只对准备读 Triton / MLIR 源码、给编译器提 PR、或给新硬件接后端的读者必要，不进入主线；读它之前至少读过 04 的《Triton——块级编程与编译器的边界》。

#### 06 通信与互联：从 NCCL 到 RDMA

> **一次 all_reduce 从调用到完成，数据在 PCIe、NVLink、InfiniBand 上是怎么流动的？为什么有时候是带宽的问题，有时候是延迟的问题？**

单卡之外的一切，训练也好、推理也好，都建立在通信之上：训练用它同步梯度和分片参数，推理用它做张量并行和 KV 传输，两者的通信模式不同，但底座相同。

八篇正文，之前有四篇前置篇，从机器、操作系统、GPU 与网络四个角度补齐正文要用的基础。正文：硬件互联：PCIe / NVLink / NVSwitch / InfiniBand / RoCE 的拓扑与带宽，NUMA 与亲和性；RDMA 与 GPUDirect；NCCL 的算法（Ring / Tree / CollNet）、channel、protocol（LL / LL128 / Simple）与拓扑探测；nccl-tests 与调优参数；集合通信的正确性、死锁与 hang 的排查；推理侧的 KV 传输层（NIXL / UCX）；MoE 的 all-to-all、DeepEP 与 GPU 发起的通信（NVSHMEM / IBGDA）。

### 计算栈：引擎

引擎是把模型、kernel、通信组织成一个持续运行的系统。五个系列分成两种基本引擎和三种变化：

- **两种基本引擎**：训练引擎（07）围绕**状态**（参数、梯度、优化器状态、激活值）组织，推理引擎（08）围绕**请求**（调度、KV cache、token 生成）组织。两者共享底层，但问题形态完全不同。
- **两类引擎放在一起**：RL 后训练（09）让它们共用一组 GPU，问题出在**两者之间**：显存归属、权重同步、异步与环境调度。
- **换一种负载**：多模态与生成模型的推理（10）与训练（11），LLM 引擎里的一部分答案不再成立。

#### 07 大规模训练工程：从并行策略到容错恢复

> **一个千卡训练任务，怎么配、怎么跑满、怎么跑一个月不倒？**

十四篇。Megatron-LM / DeepSpeed / torchtitan 的架构对比与源码导读；多维并行的实际配置与 MFU 调优；分布式 checkpoint 与恢复；容错、弹性、straggler 与 silent data corruption；训练稳定性（loss spike、梯度范数）；数据管线（tokenization、数据混合、shuffle、流式加载）；长时训练的可观测。

#### 08 大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术

> **一个文本生成请求，为什么会逐渐演化成一个涉及计算、显存、调度、通信与状态管理的复杂系统？**

十八篇：问题定义 → 指标体系 → 请求生命周期与源码调用链 → 文本变成 token（chat template） → 调度 → KV Cache → GPU 执行（含投机解码） → token 变回响应（流式还原与工具调用解析） → 多卡扩展 → PD 分离 → KV 分层与共享 → 请求形态的扩展（multi-LoRA 与多模态） → 输出形态的扩展（采样参数与结构化输出） → 模型形态的扩展（模型注册、KV 规格与 kernel） → 硬件抽象 → 线上调优（从症状到参数） → 对照 SGLang → Serving Infra 的演进。以 vLLM 为分析对象，建立一套可迁移到其他推理框架的分析方法，并用这套方法对照 SGLang。

#### 09 RL 后训练基础设施：rollout 与训练如何共享一组 GPU

> **一个 RL 后训练任务同时是一个推理服务和一个训练任务，这两样东西怎样共享一组 GPU，而不让任何一方在等另一方？**

用[《Kubernetes 上的 Ray》](/ray-actors-placement-groups-and-kuberay.html)认清 vLLM 和 verl 的 worker 怎样申请整组 GPU，再读 RL 的训练循环。

一步 RL 里生成、打分、训练三段的算力、显存与时间账（rollout 为什么占墙钟的 60–80%）；共置、分离与异步三种系统形态的利用率与正确性交换；共置下训练状态与 KV cache 的显存归属切换（vLLM 的 sleep / wake_up、SGLang 的 memory saver）；权重同步——从 FSDP / Megatron 的分片布局到 vLLM 的 TP / EP 布局，NCCL 广播、CUDA IPC、NIXL、量化传输与增量同步；异步与 off-policy 的 staleness 控制、部分 rollout、训推不一致；Agent 训练的多轮 rollout、沙箱集群与环境服务化；verl、slime、OpenRLHF、AReaL 四个框架的架构对比与源码导读；配置推导、全步 MFU、RL 状态的 checkpoint、确定性与排障。

这是 07 与 08 两条线会合的地方。它单独成一个系列，有两个原因：

1. 编排本身（显存切换、布局映射、异步修正、环境调度）是 07、08 里都没有的新机制，把两个系列各读一遍并不能得到它。
2. 框架的机制层已经稳定，可以写机制、少写实现。

算法本身（奖励、目标函数、配方）属于算法地图 L5 的[《后训练》](/post-training-from-sft-to-verifiable-rewards.html)系列。

#### 10 多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成

> **一个 7B 的 VLM 回答一个带 8 张图的问题，首 token 前的计算是回答 1000 token 纯文本的 17 倍；一个 12B 的图像模型生成一张图要 2 PFLOPs，是 7B LLM 回答一千 token 的 150 倍，时间却差不多；一个 14B 的视频模型生成 5 秒 720p 要 650 PFLOPs。这两类负载的推理系统各该长什么样？为什么 vLLM 的那一套——KV cache、连续批处理、PD 分离——对前者全部成立，在后者身上却大半用不上？**

十篇，两类负载。理解类一篇：VLM 跑在 vLLM、SGLang 的 LLM 主路径上，引擎里的机制（占位符展开、encoder 预算与缓存、多模态 prefix cache）在 08 的[《请求形态的扩展：multi-LoRA 与多模态》](/request-shapes-multi-lora-and-multimodal.html)；这一篇只做总结与补充——编码一张图相当于多少 prefill token、多图与视频让 prefill 与 KV 涨多少、编码结果缓存在哪几层、编码阶段什么时候单独部署（E / P / D）。生成类九篇：一次生成的三段（文本编码器、DiT × 步数 × CFG、VAE 解码）的 FLOPs、显存与时间账，以及为什么单请求就是 compute-bound；单卡的 attention 后端、编译、FP8 / INT4（SVDQuant）、offload 与 VAE 分块；相邻去噪步的时间冗余（TeaCache、First-Block Cache、Cache-DiT 一族）；视频的十万级 token 让 attention 占到七成之后的稀疏化（Sparse VideoGen、Radial Attention、STA）；多卡为什么用序列并行、CFG 并行与 PipeFusion 而不是张量并行；步数蒸馏与自回归视频（CausVid、Self-Forcing）之后哪些优化失效、KV cache 怎样回归；生成服务的请求形态、批处理为什么几乎不提吞吐、三段分离、LoRA / ControlNet 与异步任务 API；SGLang Diffusion、vLLM-Omni、xDiT 三个引擎的对照导读；配置推导、有损优化的质量评测与排障。

它是推理主线的**另一半**：08 讲纯文本的 LLM serving，10 讲图片进来之后多了什么（理解类）与图片作为输出时的 compute-bound serving（生成类），后者几乎每一个系统答案都与 08 相反。SGLang 与 vLLM 两个 LLM serving 主项目都把扩散 / 全模态纳入了自己的框架，图像与视频生成已经是与 LLM 并列的一类 serving 负载，做推理的 Infra 工程师绕不开它。模型本身（扩散的数学、DiT、文生图与视频配方、步数蒸馏的方法）属于算法地图 L7 的[《多模态》](/multimodal-from-vision-encoders-to-diffusion.html)系列——《扩散模型（上）——DDPM》《扩散模型（下）——score matching、flow matching 与 classifier-free guidance》《Latent diffusion、DiT 与文生图配方》《自回归图像生成与统一模型》四篇。

#### 11 多模态与生成模型的训练基础设施：从一个 batch 到一次训练

> **一个 8B 的 VLM 训一条带三张图的样本，比训一条 512 token 的纯文本贵 11 倍；FLUX 训一张 1024² 的图与 8B LLM 训 4096 token 算量相当；Wan 训一段 720p 视频是它的近九十倍。LLM 训练基础设施里哪些答案在这里照样成立，哪些要改？**

十篇。负载画像：一步训练的三段账（数据、冻结编码、主干）与它和推理的差别；数据管线：视频解码与预处理放在哪、预先算好 latent 与文本嵌入的存储账、断点续训要存什么；变长样本：分辨率分桶、序列打包与跨 rank 的负载均衡；冻结模块放在哪：文本编码器、VAE 与冻结的 ViT 是每步现算、单独部署还是预先算好；异构模型怎样切：VLM 的视觉塔与 LLM 怎样放进流水线、视频 DiT 的上下文并行；扩散训练目标对系统的影响：时间步与噪声的随机数、CFG 置空、EMA 的显存与分片；评测与训练中的采样：生成模型的评测是一次推理；步数蒸馏的训练：教师、学生、fake 三个网络的算力、显存与多卡执行；三个框架的对照与配置推导、排障。主框架 Megatron-Bridge（Qwen3-VL、FLUX、Wan 的训练配方），torchtitan 与 diffusers 作对照。

它是训练主线的**另一半**，与 10 对称：07 讲 LLM 训练，11 讲像素、帧与扩散目标进来之后多了什么。读者是做 LLM 训练基础设施、要接手多模态或生成模型训练的工程师。

### 计算栈：算子库

算子库在架构视图上与框架同一块，学习顺序却在引擎之后：先知道引擎怎样调用算子，才看得懂一个 kernel 接进引擎还缺什么、几百个算子为什么要分层。

#### 12 算子开发：从一个 kernel 到接进训练与推理引擎

> **手里有一个算得又对又快的 kernel，离「模型跑起来时真的调到它」还差哪些东西？为什么 RMSNorm 差的东西很少，低比特线性层要多做一步权重重排，attention 后端要连 KV cache 的布局一起交，MoE 层要拆成几段再拼？**

一个算子的 kernel 从哪来（用原语组合、直接手写、调外部库），怎样和前后的算子融合，几种手写的技术栈怎么写；各类算子怎样实现、在 kernel 之外各要多做什么：什么都不绑的小算子（RMSNorm、激活、RoPE，注册成 PyTorch 算子、接进 vLLM 的完整过程），低比特线性层的权重格式与重排，按请求挂不同 adapter 的 LoRA，attention 后端与 KV cache 的布局，线性注意力与 SSM 的定长递推状态，MoE 层的分段与拼接，通信算子与计算的重叠，采样与投机解码，带反向的算子、融合优化器与 FP8 训练的缩放；上线后怎样运行与排障，同一个算子的多个实现怎样选、怎样回退。证据取自 vLLM 与 PyTorch 的源码。

它排在 04 与 08 之后：04 讲 kernel 的内层循环怎么写，08 讲引擎的结构，这一个讲 kernel 写完之后接进引擎的那段工作。它是 13 的前置。读者是要自己实现算子的工程师：写 kernel 的人、读 vLLM 或 PyTorch 源码的人、给新硬件做适配的人。

#### 13 算子工程：从一个 kernel 到算子库生态

> **一个框架里几百个算子从哪里来、由谁维护、多个实现怎样共存？换了实现之后结果还对、性能不退、包还能装上，靠什么保证？**

十二篇。两类负载：推理一步与训练一步里每个算子来自哪个库，训练与推理的算子为什么契约统一、实现分离；算子治理：算子库的四层与归属、放置判据、数值契约与训推一致、调优配置与性能回归、依赖构建与交付、准入与生命周期；生态：算子在库之间的下沉与上浮、多硬件生态的形态与兼容、一个理想的算子选择层。证据取自 vLLM、PyTorch、FlashInfer、torchtitan 与 Megatron-LM 的源码。

它的问题横跨 07 与 08：前面的系列讲清了一个算子怎样定义、怎样写快，12 讲清了它怎样接进引擎、多个实现怎样选，这一个讲几百个算子作为一个整体怎样组织、怎样管。读者是负责训练框架或推理引擎的架构师，以及带算子团队的技术负责人。

### 底座：集群与资源

#### 14 集群与资源

总纲：[《集群与资源》](/gpu-cluster-and-resources.html)。

> **一个 GPU 集群如何被切分、调度和喂饱？卡坏了怎么办？**

先用三篇 Kubernetes 前置篇（最小集、扩展机制、五个实战场景）补齐基础，再列出引擎对平台的需求，然后逐项讲：容器里的 GPU（device plugin、驱动与 CUDA 版本匹配、镜像）；GPU 切分（MIG / 时间片 / MPS / HAMi，商业 vGPU 仅作对照）；AI 任务调度（Volcano / Kueue、gang scheduling、拓扑感知）、Slurm 与 Ray；RDMA 网络配置；DRA（按属性选卡、切卡，GPU 与网卡成对，整柜 NVLink）；存储与 checkpoint I/O（对象存储、并行文件系统）；集群可靠性（节点验收、坏卡的发现、隔离、修复与放回，以及要备几台节点）。

它在架构视图上是底座，在学习顺序上排在引擎之后，因为它的每个设计决定都由引擎的需求推出来。前置要求只是**跑过一个训练任务或部署过一个推理服务**、知道引擎向平台要什么（整卡、拓扑、通信、几百 GB 的权重文件）：07 或 08 读完一个就可以进入，其余引擎系列在碰到对应负载（RL 任务的两类 GPU 池、生成服务的按形状分池）时再回头读。

### 计算栈：模型服务

#### 15 模型服务

总纲：[《模型服务》](/model-serving-platform.html)。

> **一个推理引擎怎样变成可以对外提供的 API？**

五篇：推理副本与扩缩容（一个副本由哪些 Pod 组成、按什么指标扩缩、怎样排空）；Serving 平台选型（KServe、llm-d、Dynamo 各要写什么、替你生成什么，Triton Inference Server 和 Ray Serve 适合什么）；模型网关（怎样按前缀缓存和负载选副本、怎样按会话灰度）；多租户与配额（怎样按租户限额、排队、按 token 记账）；MaaS（一个请求怎样在多家供应商之间路由、切换和对账）。

### 支线：MLOps / LLMOps

#### 16 模型上线与运维

总纲：[《模型上线与运维》](/model-release-and-operations.html)。

> **一个训好的 checkpoint 怎样变成线上版本？上线之后怎样知道它跑得好不好、花了多少钱？**

四篇：从 checkpoint 到可上线的模型（格式转换、量化、与引擎版本匹配、验收、版本登记）；评测与发布（评测当作批量推理来跑、分清噪声和退化、卡不够时怎样灰度、回滚要多久、怎样把发布流程固定下来）；GPU 利用率（GPU 指标与请求指标怎样对上、分配率和有效利用率的差距去了哪里）；GPU 成本与 FinOps（钱怎样分到团队、模型和租户，账单出来之后改什么、预留多少卡）。

实验跟踪、流水线编排是 MLOps 的通用问题，与计算栈关系不大，不写。

### 支线：数据平台

#### 17 训练数据工程

总纲：[《训练数据工程》](/training-data-engineering.html)。

> **训练样本怎样用 GPU 加工出来，又怎样不间断地喂给训练？**

只讲与计算栈直接相关的五步：CPU 与 GPU 混合的数据流水线（以 Ray Data 为例，含 GPU 打分）、用 GPU 去重、合成数据的批量生成、把 PDF 变成训练文本（先分流，再分别走 CPU 抽取与 GPU OCR）、交付给训练（分片、数据版本、混合、流式读取与断点续读）。数据怎么选、怎么配比由算法地图的[《预训练数据工程》](/pretraining-data-pipeline-dedup-filtering-and-mixture.html)讲；Kafka、Flink、数据湖与通用的 Spark 内容在架构视图上标了位置，但不写。

### 横切：每一块都用得上的方法

#### 18 全栈性能诊断

总纲：[《全栈性能诊断》](/full-stack-performance-diagnosis.html)。

> **训练慢了一成、推理的 P99 突然翻倍，是哪一层的问题？**

前面每个系列只讲自己那一层怎样观测，这个系列讲怎样跨层定位：从现象出发，先判断时间花在数据、计算、通信还是等待上，再逐层收窄。五个主题：诊断方法、训练变慢、推理变慢、卡住与偶发抖动、性能回归。

#### 19 AI-Infra 开源贡献指南

> **面对一个百万行的开源项目，如何找到切入点、做出一个能被合入的改动？**

五篇。读大型代码库的方法；从 issue / RFC / roadmap 找切入点；测试、benchmark 与 PR 描述的规范，CI、review 与合入；以 PyTorch 和 vLLM 各一个真实 PR 走一遍完整流程；再以 SGLang 为例，讲怎样查清一个新项目的贡献规则。它不属于哪一块，对每一块都适用——但它是**贡献者路径**上的一段：这张地图的目标是把读者送到能改这个栈的位置，这五篇讲的就是"怎么改进上游"；只做部署与运维、不打算给上游提 PR 的读者可以跳过，下面「按目标选择路径」里只有贡献方向的路径包含它。


## 系列之间的依赖

系列之间的依赖集中在这里说明。每个系列的正文都会就地讲清所需的最小前置知识，需要展开时链接到更靠前的系列；各系列对读者的具体要求写在自己总纲的「前置要求」一节。

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 26, "rankSpacing": 44}}}%%
%% 图：系列之间的依赖：实线是必须先读，虚线是读完 07、08 中任意一个即可
flowchart LR
    S01["01 Python"] --> S03["03 PyTorch"]
    S02["02 C++"] --> S03
    S03 --> S06["06 通信与互联"]
    S03 --> PRE["前置：模型结构<br/>（算法地图）"]
    PRE --> S04["04 GPU Kernel"]
    S04 --> S05["05 ML 编译器（选修）"]
    PRE --> S08["08 vLLM"]
    S03 --> S07["07 大规模训练"]
    S07 --> S11["11 多模态训练"]
    S07 --> S09["09 RL 后训练"]
    S08 --> S09
    S07 --> S18["18 全栈性能诊断"]
    S08 --> S18
    S08 --> S10["10 多模态推理"]
    S08 --> S17["17 训练数据工程"]
    S08 --> S12["12 算子开发"]
    S04 --> S12
    S12 --> S13["13 算子工程"]
    S07 --> S13
    S07 -.-> S14["14 集群与资源"]
    S08 -.-> S14
    S14 --> S15["15 模型服务"]
    S08 --> S15
    S15 --> S16["16 模型上线与运维"]
    S19["19 开源贡献（任何阶段）"]

    classDef lang fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef core fill:#fff7e0,stroke:#c98a00,color:#222
    classDef opt fill:#f7f7f7,stroke:#aaa,stroke-dasharray:4 3,color:#444
    classDef base fill:#f0f0f0,stroke:#888,color:#222
    classDef ops fill:#eef8f0,stroke:#4d9a5c,color:#222
    classDef cross fill:#f6effa,stroke:#8e5bb5,color:#222
    class S01,S02,S17 lang
    class S03,S04,S06,S07,S08,S09,S10,S11,S12,S13,S15 core
    class S05,PRE opt
    class S14 base
    class S16 ops
    class S18,S19 cross
```

图上没有画出、读过更好的几条：06 → 07、12，04 → 08，10 → 11，07 → 17。

几条主要的依赖关系：

- **01、02 → 03**：读 PyTorch 源码需要两门语言。Python 部分主要用到 01 的动态机制和内存管理；C++ 部分主要用到 02 的所有权、模板和静态注册。
- **模型结构 → 04、08**：kernel 系列的 attention 和量化篇、vLLM 系列的 KV cache 篇，都把模型结构当作已知。两个前置系列的代码用 PyTorch 写，所以排在 03 之后。
- **04 → 05（选修）**：编译器系列顺着 Triton 的编译流水线自上而下，把 04 的《Triton——块级编程与编译器的边界》那张六层图的每一层打开；读者要先会写 Triton kernel、读过 TTGIR 与 PTX。03 的《编译执行与图优化》（Dynamo → AOTAutograd → Inductor）是它的另一个入口，但不是必需。
- **03 → 06、07**：通信系列假设读者知道并行策略需要哪些集合通信原语，训练系列假设读者用过分布式训练；03 的《分布式 PyTorch（上）》和《分布式 PyTorch（下）》建立了这两个基础。
- **07、08 → 09**：RL 后训练把训练器与推理引擎放进同一个循环；它把两者当作黑盒使用，但读者必须知道黑盒里的状态放在哪、KV cache 有多大，才能理解显存切换与权重同步在搬什么。
- **08 → 10**：理解类那一篇直接站在 08 的《请求形态的扩展》上，只补服务侧的账；生成类的每个结论都是对照 LLM serving 说的（没有 KV、compute-bound、batch 无益、时长可预测），读者必须先知道 08 的那一套是什么。算量规则 $$2PN + 4LN^2d$$ 来自《现代 LLM 结构》，10 在它上面加了"每 token 经过的参数"与序列长度这两个维度。
- **07 → 11**：每篇都从 07 里 LLM 训练的做法出发，讲这里多了什么、变了什么。10 不是前置，但它算过的同一批模型（FLUX、Wan）的推理账可以对照着读。
- **04、08 → 12**：算子开发把 kernel 的写法与引擎的结构当作已知：04 的 Roofline 与量化 kernel、08 的 GPU 执行，再加上 03 的 Dispatcher 与自定义算子。
- **07、12 → 13**：算子工程把单个算子的实现与选择（12）和训练的显存账（07）当作已知，在它们之上讨论几百个算子怎样分层、归属和交付。
- **07、08 → 14**（读完其中一个即可进入）：平台的设计决定来自引擎的需求。RL 任务（09）与生成服务（10）对平台有另外的要求，碰到时再读。
- **08、14 → 15 → 16**：模型服务把引擎的副本放到集群上，再加一层路由与计费；上线与运维管的是这些副本的版本和成本。
- **08 → 17**：给样本打分、合成数据都是离线的批量推理，要先知道引擎怎样跑满一张卡。
- **07、08 → 18**：跨层诊断要先知道训练一步和推理一步各由哪些阶段组成。

"自治"和"依赖"并不矛盾：依赖描述的是**最佳阅读顺序**，自治保证的是**任何一个系列都能单独读懂**。每个系列都会在正文中保留理解它自己所需的最小知识集，深入的展开只在一个系列出现。例如集合通信原语的语义在 03 和 06 都会出现，但 NCCL 的实现细节只在 06；CUDA 执行模型的最小概念在 03 中出现，完整展开只在 04。


## 按目标选择路径

编号给出的是**自底向上**的顺序：先备齐前置，再读用到它的系列，读的时候不用回头。它不是唯一的走法。

### 自顶向下：先看系统怎样服务一个请求，再往下追

有后端经验、想先看到全貌的读者可以反过来走：从最熟悉的「一个服务」开始，读到一个解释不了的问题，再下到能回答它的那一层。

| 步 | 先读 | 读完会碰到的问题 | 往下到 |
|---|---|---|---|
| 1 | 15 模型服务：推理副本与扩缩容、模型网关两篇 | 为什么扩一个副本要等好几分钟？为什么同一个会话要路由到同一个副本？ | 08 |
| 2 | 08 vLLM：1–3、5、6 篇 | KV cache 为什么这么大？一次前向算了什么？ | 前置知识：模型结构 |
| 3 | 《现代 LLM 结构》的算量与访存量、KV cache 两篇；没写过 Transformer 的先读《Transformer 原理与实现》 | 一张卡放不下怎么办？ | 08 的 9、10 篇，06 |
| 4 | 06 通信与互联 | 一步里除了通信，时间都花在哪些 kernel 上？ | 08 的 7 篇，04 |
| 5 | 04 GPU Kernel | 引擎的一行 Python 怎样调到这个 kernel？ | 03（7、8 篇），12 |
| 6 | 03 PyTorch 与 12 算子开发 | C++ 源码读不懂 | 02 |

Table: 自顶向下的阅读路线：每一步碰到的问题决定下一步读什么

- **训练方向同理**：从 14 集群与资源进入，下一步换成 07，再往下到 06、04。
- **每一步都要能停**：带着问题去读下面一层，问题答上来就可以返回，不必把那个系列读完。
- **代价是要回头**：上层系列会用到还没读过的概念，正文就地给了最小解释，第一遍允许只知道它是什么。

### 按方向挑选

十九个系列全部读完是一条完整的路径，但大多数读者有更具体的目标。含 19 的只有贡献方向的路径；其余路径不以给上游提 PR 为目标，不含它。表里的「模型结构」指前置知识的两个系列。

| 目标 | 路径 | 说明 |
|---|---|---|
| 写 kernel，给 vLLM / SGLang / FlashInfer / PyTorch 贡献算子 | 02 → 03（2、7、8、11 篇）→ 模型结构 → 04 → 08（3、5–7 篇）→ 12 → 19 | 04 讲 kernel 怎样写快，12 讲怎样接进引擎 |
| 分布式训练基础设施 | 03（4–6、11–13 篇）→ 模型结构 → 06 → 07 → 14 | 重心在状态、通信与容错 |
| 推理系统与 LLM Serving | 03（2、4、11–13 篇）→ 模型结构 → 08 → 06 → 04（8、9 篇）→ 15 | 先建立系统视角，再向下到通信和 kernel，最后看怎样对外提供服务 |
| 图像 / 视频生成的推理服务 | 《现代 LLM 结构》→ 08（1–3、5、6、9 篇）→ 10 → 04（8、9 篇）→ 06 | 08 只需读到知道 KV、批处理与 TP 在解决什么；10 的每一篇都对照它 |
| 多模态与生成模型的训练 | 03（4–6、11–13 篇）→ 《现代 LLM 结构》→ 06 → 07 → 10（1、2 篇）→ 11 | 07 读完再进 11；10 的前两篇给出同一批模型的推理账，11 的算量直接沿用它的公式 |
| RL 后训练基础设施 | 03（4–6、12、13 篇）→ 模型结构 → 07（1、2、8 篇）→ 08（1–3、5、6、9 篇）→ 09 | 训练与推理两条线会合的方向；07、08 只需读到能理解状态与 KV 的字节数 |
| AI 平台与集群 | 01 → 03（1、4–6、11–13 篇）→ 08（1–3、5、6 篇）→ 07（8、9 篇）→ 14 → 15 → 16 | 平台工程师不写 kernel，但要知道引擎对资源层提出了什么要求 |
| 训练框架 / 推理引擎的架构与算子团队 | 03（7–10 篇）→ 04 → 08 → 07 → 12 → 13 | 先知道单个算子怎样定义、写快、接进引擎，再看几百个算子怎样分层、归属、保证正确与性能 |
| 读懂源码，暂时不定方向 | 01 → 02 → 03 → 模型结构 | 到这里具备阅读这个领域几乎任何项目源码的基础，再按兴趣向下（04、06）或向上（07–16） |

Table: 按目标选择的 Infra 学习路径


## 与算法工程师地图的关系

这张地图与[《AI 算法工程师学习地图》](/ai-algorithm-engineer-learning-roadmap.html)有大量重叠的名词——Python、PyTorch、CUDA、Transformer、LoRA、量化、混合精度、DDP / FSDP。重叠是正常的：两类工程师面对同一个系统。分工用一条规则说清：

> **同一个主题，算法地图回答"为什么这样建模、效果如何"，Infra 地图回答"在硬件上花多少钱、系统怎么实现"。**

| 重叠主题 | Infra 地图负责（本图） | 算法地图负责 | 本图系列 |
|---|---|---|---|
| Python | 语言机制、运行时、内存、C 扩展、交付 | 会写、会读训练代码 | 01 |
| PyTorch | Dispatcher、Autograd 引擎、编译、分布式通信栈的实现 | Tensor / Autograd / Module / DataLoader / AMP / DDP 的用法 | 03 |
| GPU / CUDA | CUDA 编程模型、访存、Tensor Core、Triton、FlashAttention 的实现 | 算力与带宽两个上限、显存去向、为什么 batch 大才快 | 04 |
| Transformer 结构 | 拿来用：以参数量、FLOPs、KV 字节数决定优化什么 | 结构怎样工作、为什么这样改、每处改动的参数量与 FLOPs | —（算法地图的两个结构系列） |
| 量化 | 量化 kernel、权重格式与重排 | 选哪种方法、精度损失多大、字节数与收益区间 | 04 |
| LoRA | 多 LoRA 服务的 kernel 与调度 | 参数与状态的账、微调配方、秩与目标矩阵的选择 | 08 |
| 投机解码 | 引擎中的实现与调度 | 加速比的数学、草稿模型的训练、接受率 | 08 |
| 混合精度 / FP8 | kernel 与 FP8 训练的缩放怎样实现 | 格式、累加精度、用法与对训练稳定性的影响 | 04 · 12 |
| 分布式训练 | 并行策略、checkpoint、容错、MFU | DDP / FSDP 的启用、并行度对配方的影响 | 03 · 07 |
| 推理系统机制 | PagedAttention、continuous batching、chunked prefill、PD 分离 | 知道存在；自己的结构对它们意味着什么 | 08 |
| RL 后训练 | rollout 引擎与训练器的共置 / 分离 / 异步、显存切换、权重同步、环境调度 | 算法：奖励、目标函数、配方 | 09 |
| 数据管线 | tokenization 离线化、流式加载、打包的**实现** | 数据配比、质量、去重的**决策** | 07 · 17 |
| 多模态 | 理解模型：encoder 的调度与缓存、image token 的 KV、请求形态；生成模型：compute-bound 的推理、序列并行、跨步缓存、生成服务 | VLM 架构选择、对齐训练、扩散模型的数学与配方 | 08 · 10 · 11 |

Table: Infra 地图与算法地图的重叠主题分工

两张地图的交点是《Transformer 原理与实现》与《现代 LLM 结构》：它们归算法地图，也是本地图的前置知识。它们讨论的对象，即模型作为一个计算对象的成本，恰好是两类工程师对话的语言：Infra 工程师从中知道要优化什么，算法工程师从中知道自己的每个结构决定在硬件上花多少钱。


## 边界与说明

### 主线与替代品

地图以 **NVIDIA GPU + CUDA、PyTorch、vLLM** 为主线，因为它们是当前开源 AI-Infra 的事实标准，源码和社区都最活跃。同一位置的替代品会在相关系列中提及，但不展开：

| 位置 | 主线 | 同位替代品 |
|---|---|---|
| 硬件与软件栈 | NVIDIA GPU · CUDA | AMD ROCm / HIP · 华为 CANN · Intel oneAPI · Google TPU / XLA |
| 训练框架 | PyTorch · Megatron-LM · DeepSpeed · torchtitan | JAX · TensorFlow |
| 推理引擎 | vLLM | SGLang · TensorRT-LLM · LMDeploy · llama.cpp |
| 调度与平台 | Kubernetes · Volcano / Kueue · Slurm · Ray | — |

Table: 主线技术与同位替代品

学会主线之后迁移到替代品的成本，远低于一开始就同时学几套。

### 不在地图上的内容

- **算法与训练方法**：预训练配方、数据配比、SFT、RLHF / DPO / GRPO、评测、多模态的对齐训练、扩散模型的数学与配方。这些属于[算法工程师的地图](/ai-algorithm-engineer-learning-roadmap.html)；10、11 只讲多模态与生成模型的推理与训练系统。
- **数据平台与 MLOps 的通用部分**：数据集成与消息队列（Kafka）、流计算（Flink）、湖仓、Spark 作业，以及实验跟踪、流水线编排、特征平台。架构视图标出了它们的位置，但两条支线只写与计算栈直接相关的部分。
- **经典机器学习与前 Transformer 时代的深度学习**：scikit-learn 一族、XGBoost、CNN / RNN 的模型谱系。AI-Infra 的负载以 Transformer 为主，CNN 时代的推理基础设施（TensorRT、Triton Inference Server）只在 15 作为 serving 平台出现。残差连接、LayerNorm 这些 Transformer 借用的部件，《Transformer 原理与实现》在需要处直接给出；想系统补的话，算法地图的 [L2 经典机器学习](/classical-machine-learning-in-the-llm-era.html)与 [L3 深度学习基础](/deep-learning-foundations.html)两个系列各十篇。
- **NLP 基础与 tokenizer**：分词算法（BPE / SentencePiece）、词向量、n-gram。tokenizer 在本图中只以它对系统的影响出现：词表大小决定 embedding 与 lm_head 的参数量（现代 LLM 结构 01）、tokenize / detokenize 在推理引擎里留在 CPU 侧的进程（08 的《vLLM 设计理念与整体架构》）、离线 tokenization 与 `.bin / .idx` 索引（07 的《训练数据管线》）。算法侧的完整讲法在预训练系列的[《分词与词表：BPE、词表大小与 token 效率》](/tokenizer-vocabulary-and-token-efficiency.html)。
- **通用后端与云原生知识的系统课程**：Kubernetes、计算机网络、Linux 系统编程。地图假设读者有后端工程基础，只在用到的地方补最小集：06 的四篇前置篇讲机器、操作系统、GPU 与网络，14 的三篇前置篇讲 Kubernetes。
- **端侧推理、推荐系统推理与 embedding / rerank 服务**：llama.cpp 一类端侧引擎、以稀疏特征和大 embedding 表为主的推荐模型、只做一次前向的向量化服务。它们的瓶颈与数据中心里的 LLM 训练和推理不同，本图不展开。
- **数学的系统课程**：不从零讲线性代数、概率与优化。但 AI-Infra 用到的数学是一个很小的子集，列出来比一句"另有课程"更有用；每一条在算法地图的 [L0 数学系列](/math-for-ai-algorithm-engineers.html)里都有一篇从定义讲起：

  | 数学 | 用在哪里 | L0 系列 |
  |---|---|---|
  | 矩阵乘法的形状规则、转置、分块 | 现代 LLM 结构《从 GPT-2 到 Llama》《前向的算量与访存量》的参数量与 FLOPs；04 的 GEMM 分块 | [《向量、矩阵与形状》](/vectors-matrices-shapes-and-flops.html) |
  | 范数、误差的相对与绝对量 | 现代 LLM 结构《浮点格式、数值稳定性与混合精度》的数值误差与量化误差 | [《内积、范数与余弦相似度》](/inner-product-norms-and-cosine-similarity.html) |
  | softmax、交叉熵、KL 散度 | 现代 LLM 结构《投机解码》的分布等式；04 的 online softmax | [《从最大似然到交叉熵》](/from-maximum-likelihood-to-cross-entropy.html)、[《熵、交叉熵与 KL》](/entropy-cross-entropy-and-kl-to-dpo.html) |
  | 期望、概率分布的基本操作 | 现代 LLM 结构《MoE 的路由、激活参数量与通信形态》的期望激活专家数、《投机解码》的期望接受长度 | [《概率入门》](/probability-basics-language-model-as-conditional-distribution.html) |
  | 链式法则 | 03 的《自动求导与动态计算图》 | [《导数、梯度与链式法则》](/derivatives-gradients-chain-rule-and-policy-gradient.html) |
  | 指数加权平均 | 07 的《训练任务的状态解剖》里 Adam 状态与它的 8 字节/参数 | 算法地图 L3 [优化器](/optimizers-from-sgd-to-adamw.html)一篇 |
  | 幂律与对数坐标 | 预训练系列的 scaling law、04 与 06 的 Roofline 与带宽-延迟模型 | [《统计推断与拟合》](/statistical-inference-and-fitting-scaling-laws.html) |

  Table: AI-Infra 用到的数学子集及其在 L0 系列中的位置

  超出这张表的推导，两个模型结构系列会在需要处自带。
- **Agent 框架与应用层**：RAG、工具调用、编排框架、Prompt 工程。它们在推理引擎之上，属于应用开发，是[第三张地图](/ai-application-engineer-learning-roadmap.html)的内容。

### 版本与时效

各系列在自己的总纲中声明版本基线。总的原则是：**机制比 API 稳定，分析方法比具体数字稳定**。地图本身描述的是知识的结构，这个结构在近几年是稳定的；变化快的是每一层里的具体项目和接口。

### 关于"AI-Infra 专家"

这张地图的目标是**贡献者**，不是"专家"：读完之后能够在这些项目里读懂源码、定位问题、做出改动。专家是在某一层长期工作的结果，地图只负责把人送到那一层的入口。


## 系列总览

| # | 系列 | 位置 | 篇数 | 时长 |
|---|---|---|---|---|
{% include series-row.html key="python-for-ai-infra" layer="入门" %}
{% include series-row.html key="cpp-for-ai-infra" layer="入门" %}
{% include series-row.html key="deep-dive-into-pytorch" layer="计算栈：框架" %}
{% include series-row.html key="gpu-kernel-engineering" layer="计算栈：GPU 计算软件栈" %}
{% include series-row.html key="ml-compilers" layer="选修" %}
{% include series-row.html key="communication-and-interconnect" layer="计算栈：GPU 计算软件栈" %}
{% include series-row.html key="large-scale-training" layer="计算栈：引擎" %}
{% include series-row.html key="deep-dive-into-vllm" layer="计算栈：引擎" %}
{% include series-row.html key="rl-post-training-infra" layer="计算栈：引擎" %}
{% include series-row.html key="diffusion-inference-infra" layer="计算栈：引擎" %}
{% include series-row.html key="multimodal-training-infra" layer="计算栈：引擎" %}
{% include series-row.html key="operator-development" layer="计算栈：算子库" %}
{% include series-row.html key="operator-engineering" layer="计算栈：算子库" %}
{% include series-row.html key="gpu-cluster-and-resources" layer="底座：集群与资源" %}
{% include series-row.html key="model-serving-platform" layer="计算栈：模型服务" %}
{% include series-row.html key="model-release-and-operations" layer="支线：MLOps / LLMOps" %}
{% include series-row.html key="training-data-engineering" layer="支线：数据平台" %}
{% include series-row.html key="performance-diagnosis" layer="横切" %}
{% include series-row.html key="contributing-to-ai-infra-open-source" layer="横切" %}

Table: Infra 地图已有文章的系列：位置、篇数与时长

{% assign infra_map = site.data.series_index.roadmaps | where: "key", "ai-infra" | first %}{% assign infra_main_hours = infra_map.hours | minus: site.data.series['ml-compilers'].hours | round %}时长按每分钟 450 字估算通读一遍的量（含代码，由构建时统计各篇字数得出），表里的系列去掉选修合计约 {{ infra_main_hours }} 小时，加选修约 {{ infra_map.hours | round }} 小时，不含前置知识的两个系列。篇数与时长只计正文；每个系列末尾另有一篇「系列总结与通关自测」（逐篇回顾 + 判断计算 / 跨篇综合 / 面试题三段自测），读完正文再做。这是给贡献者的深度；只想建立系统视角的读者，先读各系列的总纲，再按「按目标选择路径」挑篇。

### 配套代码

文中引用的数字与输出由 [ai-learning-labs](https://github.com/arganzheng/ai-learning-labs) 里的脚本跑出来，按系列 key 分目录，文章末尾的"配套代码"链接指向对应目录。本地图上有代码的系列：

| # | 目录 | 需要 |
|---|---|---|
| 01 | `python-for-ai-infra/` | Python 3.10+ 标准库 |
| 02 | `cpp-for-ai-infra/` | C++17 编译器 + make；mini-c10 逐篇长成 |
| 前置知识 | `transformer-and-llm/` | Transformer 的手算、极小 GPT 与 nanoGPT 实训；`llm_cost_*.py` 算参数量、FLOPs、访存与 KV |
| 04 | `gpu-kernel-engineering/` | 《从 CUDA 到昇腾》的 Ascend C 工程与分块账本；账本 NumPy 即可，跑算子需 CANN 与昇腾设备 |
| 07 | `large-scale-training/` | 各篇的状态、并行、checkpoint、容错与稳定性小实验，CPU 版 PyTorch；checkpoint 与容错两篇用多进程 gloo |
| 09 | `rl-post-training-infra/` | 《负载画像》的账本，纯 Python；后续实验需 verl 与 8 卡 |
| 10 | `diffusion-inference-infra/` | 《负载画像》的账本（三段 FLOPs / 显存 / 时间、五个模型预设），纯 Python |
| 12 | `operator-development/` | 各篇算子的参考实现与检查，只依赖 PyTorch，CPU 可跑；`triton_*.py` 另要 Triton 3.8 |
| 14 | `gpu-cluster-and-resources/` | 《集群可靠性》的备机数、熔断概率与检查开销，只用 Python 标准库；《DRA》的分配、《AI 任务调度》的 gang 与借用回收，在 kind 里跑，不需要 GPU；《RDMA 进容器》的 Soft-RoCE 实验；《存储与 checkpoint I/O》的条带计算与写入测试 |
| 17 | `training-data-engineering/` | 《CPU 与 GPU 混合的数据流水线》《交付给训练》的小脚本，CPU 可跑 |

Table: 配套代码按系列的目录与依赖

03、05、06、08、11、13、15、16、18、19 以源码走读和公开案例为主，04 的 CUDA 主线实验也还没有收录，示例直接给出命令与输出，暂无单独目录（05 的全部 IR 由文中给出的 `triton-opt` / `mlir-opt` / `llc` 命令在本地复现）。

**哪些需要硬件，哪些不需要**：01、02、03、12、17、14 的备机数脚本、两个前置系列与两本账本（09 与 10 的《负载画像》）在笔记本上就能跑——Python、C++ 编译器、CPU 版 PyTorch 足够，03 的 Dispatcher 与 Autograd 走读也可以在 CPU 上打断点单步跟。04 GPU Kernel 与 06 通信必须有 NVIDIA 卡（Mac 的 MPS 不能跑 CUDA，FlashAttention、NCCL 也没有 Mac 实现），按小时租一张卡足以完成 04 的全部实验；07 大规模训练与 09 的 verl 实验要多卡，文中给的是源码走读与可以对照日志验算的账本。08 vLLM 在 CPU 上能装能跑（`VLLM_TARGET_DEVICE=cpu`），足够走读调度与 KV 管理的代码路径，但性能数字要在卡上看。没有卡不妨碍读完这张地图——所有"千卡""H100"的数字都是算出来的，读者可以用同一套公式验算。选修 05 特意全程不用 GPU：Homebrew 的 LLVM（`mlir-opt` / `opt` / `llc`）与 macOS 上从源码构建的 Triton 编译器（`triton-opt`、lit 测试、从 Python 编到 PTX 与 AMD ISA）足够跑出文中每一份 IR，只有最后把 cubin 跑起来那一步需要卡。



## 最终目标

读完这张地图上的系列之后，面对一条训练日志或一个推理服务的性能问题，读者应该能够沿着整个栈追问下去：

| 追问 | 答案来自 |
|---|---|
| 这行 Python 代码调用了哪个算子？ | 01 · 03 |
| 算子怎么分发到 CUDA 实现？那段 C++ 在做什么？ | 02 · 03 |
| 这个 kernel 读写多少字节、离硬件极限多远？ | 模型结构 · 04 |
| 多卡之间的通信走了什么路径、为什么是这个耗时？ | 06 |
| 训练框架为什么这样切分状态？推理引擎为什么这样调度请求？ | 07 · 08 |
| RL 训练里推理引擎和训练器怎样轮流用同一组 GPU？新权重怎么进引擎？ | 09 |
| 一个带图请求比纯文本慢多少、贵在哪？一张图 / 一段视频的生成为什么 FLOPs 是 LLM 的几百倍、时间却相近？它的服务为什么不用 KV cache 与连续批处理？ | 10 |
| 这个算子为什么放在这个库？有几个实现、选了哪个？换了实现结果还对吗？ | 12 · 13 |
| 集群为什么把任务放在这几张卡上？坏了一张卡怎么办？服务为什么这样扩缩容？ | 14 · 15 |
| 新模型怎样上线、怎样回滚？一百万 token 花多少钱？ | 16 |
| 样本为什么供不上训练？ | 07 · 17 |
| 整体变慢了，先查哪一层？ | 18 |
| 发现问题之后，怎么把修复合入上游？ | 19 |

Table: 读完 Infra 地图后能追问的问题与答案来源

十九个系列不是为了覆盖更多名词，而是为了让这条追问链没有断点。
