---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（15）：硬件形态的扩展：Platform 与硬件插件
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-26
---

> **更新 @2026-12-26**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0（2026-12-07）与 vllm-ascend v0.35.0rc1（2026-12-22）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.35.0（tag `4cc0dd4`, 2026-12-07）源码剖析，昇腾插件部分基于 vllm-ascend v0.35.0rc1（tag `4ec4888`, 2026-12-22，配套 vLLM v0.35.0）。文中文件路径、类名和函数名均以这两个版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

一个推理引擎要承受四种外部变化：输入、输出、模型、硬件。前三种分别在[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)（同一个 batch 里的请求各带 LoRA、各带图片）、[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)（采样参数与结构化输出）和[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)（新模型怎样接进来）里讲过。它们都还是软件侧的变化。

硬件也在快速变化。GPU 不再是唯一选择，AMD ROCm、华为昇腾、Intel XPU、Google TPU 以及各种专用加速器，都在参与大模型推理基础设施的竞争。和模型一样，硬件也是**部署级**的变化：一个实例启动时就定下，运行中不会变。

这就带来一个问题：

> **如何让同一套 Serving 逻辑运行在不同芯片上，同时避免芯片差异渗透到 Scheduler、KV Cache 和请求生命周期管理之中？[^q0]**

vLLM 的做法不是在核心代码里堆积更多硬件分支，而是建立一个平台抽象 `Platform`，再允许硬件厂商把实现放进主仓库之外的插件里。本篇先看一次请求经过哪些模块、哪几步默认按 CUDA 写，再逐个看这几步怎样换掉，最后用昇腾插件 vllm-ascend 对照一遍。

## 一、总览：换一块芯片，哪些模块要换

### 1. 本篇的主线

全篇跟着一个动作走：把一块新芯片接进来。先看一次请求经过哪些模块、哪几步碰到芯片；这几步默认都按 CUDA 写，换芯片时这几个前提都不成立。核心代码里不许出现芯片名，所以判断都收到 `Platform` 一处：启动时先认出平台，之后核心的提问都经过它，kernel 也按它分派。这些路径的实现可以放在主仓库之外的插件里，但有一部分放不出去。最后用五条检查验收：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：本篇主线：一块新芯片从被认出来到验收
flowchart TB
    subgraph CH1["总览（第一章）"]
        direction TB
        C8["<b>一次请求在异构硬件上的执行路径</b><br/>• Engine、Scheduler、KV Cache Manager 不关心设备<br/>• Worker 管设备生命周期，Attention Backend 调平台 kernel"]
        C1["<b>路径上默认成立的三个前提</b><br/>• ① 设备：用 torch.cuda 管理设备、显存和 stream<br/>• ② kernel：attention 和常用算子都有 CUDA 实现<br/>• ③ 通信：多卡之间走 NCCL"]
        C8 -- "碰到芯片的几步，默认都按 CUDA 写" --> C1
    end
    C2["<b>原则：核心代码里不出现芯片名（第二章）</b><br/>• Scheduler、KV Cache、请求生命周期不许做设备判断<br/>• 判断只允许发生在一个地方：Platform"]
    subgraph ENTRY["Platform：统一入口（第三到五章）"]
        direction TB
        C3["<b>启动：先把平台认出来（第三章）</b><br/>• 内置五种和插件都探测一遍，插件优先，命中两个就报错<br/>• 认出来之后，就是这个进程里唯一的入口"]
        C4["<b>核心的提问都走这个入口（第四章）</b><br/>• 前提 ①：换成哪个 Worker 和 ModelRunner<br/>• 前提 ③：换成哪个通信实现<br/>• 配置检查、能力查询"]
        C5["<b>kernel 按平台分派（第五章）</b><br/>• 前提 ②：attention 用哪个后端<br/>• 平台自己的 kernel 从哪导入，CustomOp 绑定哪个 forward<br/>• 有专门实现的模型，用哪个平台目录<br/>• 和上面换 Worker、换通信一样，是并行的路径，不是一棵继承树"]
        C3 -- "认出来之后，核心怎样向它提问" --> C4
        C4 -- "Worker 换好了，层里的计算还要换" --> C5
    end
    subgraph OOT["实现放到主仓库之外（第六到八章）"]
        direction TB
        C6["<b>Out-of-Tree 插件架构（第六章）</b><br/>• 插件依赖主仓库的接口与自家运行时<br/>• 硬件厂商可以独立发布适配版本<br/>• 用 entry point 登记，最少要写哪几个类"]
        C7["<b>昇腾适配要解决的七项（第七章）</b><br/>• 平台识别与注册、Worker 与设备生命周期<br/>• Attention Backend、KV Cache 与内存管理<br/>• 算子、量化、分布式通信<br/>• 每一项由 vllm-ascend 的哪个类实现"]
        C9["<b>但有一部分放不出去（第八章）</b><br/>• 接口本身要加方法时得改主仓库<br/>• 主仓库还没改，插件只能在运行时打补丁（52 个文件）<br/>• 「主仓库完全不用改」是误解"]
        C6 -- "用昇腾逐项对照" --> C7
        C7 -- "哪些仍要回主仓库" --> C9
    end
    C10["<b>验收：五条检查（第九章）</b><br/>• 核心里还剩几处设备判断：v1/core 2 行，全仓库 1047 行<br/>• 能力能不能被查询、不支持的配置能不能提前失败<br/>• 插件能不能独立演进<br/>• 以及最后一条：是「能跑」还是「跑得好」"]
    CH1 -- "换一块芯片，三个前提都不成立" --> C2
    C2 -- "判断收到哪里：先认出平台" --> ENTRY
    ENTRY -- "这些路径的实现由谁提供" --> OOT
    OOT -- "接好之后怎样验收" --> C10
    classDef rule fill:#f5f5f5,stroke:#616161;
    classDef path fill:#e3f2fd,stroke:#1565c0;
    classDef plug fill:#eff9f4,stroke:#4b9477;
    classDef run fill:#f3e5f5,stroke:#7b1fa2;
    classDef check fill:#fff8e1,stroke:#f9a825;
    class C1,C2 rule;
    class C3,C4,C5 path;
    class C6,C7,C9 plug;
    class C8 run;
    class C10 check;
```

**说明**：

- **一次请求的执行路径**（[第一章第 2 节](#2-一次请求在异构硬件上的执行路径)）：先看一次请求经过哪些模块。设备相关的只有 Worker、Attention Backend 和底下的设备，Engine、Scheduler、KV Cache Manager 都不关心设备。
- **三个前提**（[第一章第 3 节](#3-路径上默认成立的三个前提)）：碰到芯片的几步，默认都按 CUDA 写。前提 ① 和 ③ 在第四章换掉，前提 ② 在第五章换掉。
- **核心代码里不出现芯片名**（[第二章](#二原则serving-核心不认芯片)）：这是全篇唯一的原则，后面所有机制都是为了让它成立。它也给出了一个可以数的判据，第九章第 1 节就按这个数来验收。
- **先把平台认出来**（[第三章](#三platform-的解析启动时认出当前平台)）：识别发生在启动最早的阶段，而且每个进程各做一次。候选全部探测一遍，再按「插件优先、只能命中一个」的规则选。
- **核心的提问都走这个入口**（[第四章](#四platform-的接口换类改配置查能力)）：`Platform` 的方法分三类：返回类名、检查和改写配置、回答能力。Worker、通信实现就是这样换掉的。
- **kernel 按平台分派**（[第五章](#五kernel-的平台分派attention-backendcustomop-与模型目录)）：attention 的选择、kernel 的导入、CustomOp 的绑定、模型目录的选择彼此独立，所以一块芯片可以先只实现必需的几项就跑起来，其余算子退回 PyTorch 实现。[第五章第 5 节](#5-为什么-attention-要单独做选择)解释为什么 attention 还要额外做一层选择。
- **Out-of-Tree 插件架构**（[第六章](#六硬件插件实现放在主仓库之外)）：新硬件的实现放在主仓库之外；插件化的收益不是「不用改代码」，而是「改的代码不在别人的发布节奏里」。
- **昇腾适配要解决的七项**（[第七章](#七昇腾插件七项能力各由哪个类实现)）：平台识别、Worker 与设备生命周期、Attention Backend、KV Cache、算子、量化、通信，逐项对照 vllm-ascend 用哪个类实现。
- **但有一部分放不出去**（[第八章](#八插件的边界给主仓库打的补丁)）：凡是要给抽象加一个新方法、或者核心流程要多一个挂点的情况，都得回主仓库。主仓库还没改的时候，插件只能在运行时替换主仓库的类，这些补丁的位置就是边界的真实位置。
- **五条检查**（[第九章](#九验收五条检查)）：前四条查解耦，最后一条查性能。两类问题的处理方式完全不同：解耦问题能靠重构解决，性能问题只能靠特化 kernel（[《模型形态的扩展》第六章](/model-shapes-registration-kv-specs-and-kernels.html#六抽象的边界仍需特化-kernel)讲的那件事）。

把这条线和三道边界对起来：**平台抽象**是第三、四章，Serving 核心只依赖 `Platform` / `current_platform` 提供的能力，不依赖具体芯片；**后端选择**是第五章，Platform、Attention Backend 与 kernel 之间是几条并行路径而不是一棵继承树；**插件扩展**是第六到八章，Out-of-Tree 机制让新硬件放到主仓库之外独立演进。

### 2. 一次请求在异构硬件上的执行路径

先看一次请求经过哪些模块。下图是 decode 的一步，类名来自 vLLM v0.35.0 和 vllm-ascend v0.35.0rc1：

```mermaid
%% 图：一次请求在异构硬件上的执行路径：设备无关的 EngineCore 下发 SchedulerOutput，平台的 Worker 与 Attention Backend 落到设备
sequenceDiagram
    participant Core as EngineCore：Scheduler、KVCacheManager<br/>（设备无关）
    participant Worker as Worker 与 ModelRunner<br/>（gpu_worker.Worker 或 NPUWorker）
    participant Attn as Attention Backend<br/>（FlashAttentionBackend 或 AscendAttentionBackend）
    participant Device as GPU / NPU

    Core->>Core: schedule()：排队、分配 KV 块
    Core->>Worker: SchedulerOutput（请求 id、token 数、block_ids，没有任何设备信息）
    Note over Worker,Device: ① 设备、显存、stream 由 Worker 管
    Worker->>Worker: 由 block_ids 算出 slot_mapping、attention metadata
    Worker->>Device: Embedding、GEMM、RMSNorm 等（② 每个算子用平台的实现）
    Worker->>Attn: 每一层的 attention
    Attn->>Device: 平台的 attention kernel（②）
    Worker->>Device: TP 下每层的 all-reduce（③ 平台的通信库）
    Device-->>Worker: logits，采样得到 token
    Worker-->>Core: ModelRunnerOutput（token id）
    Core->>Core: update_from_output()：更新请求状态、释放块
```

在这条路径中：

- API 层不关心设备；
- Engine 不关心设备；
- Scheduler 不关心设备；
- KV Cache Manager 不关心设备，它只管块号；
- Worker 负责设备生命周期；
- Attention Backend 负责关键的 attention 实现；
- Platform 负责能力查询、扩展加载和平台组件选择，图里没有画它，因为它不在请求的数据路径上，只在启动时决定上面每个框用哪个类。

这就是硬件解耦真正想要达到的效果：

> **上层流程保持稳定，底层实现可以替换。**

### 3. 路径上默认成立的三个前提

图里标了 ①②③ 的几步碰到芯片。vLLM 最早只跑在 NVIDIA GPU 上，这几步的默认写法都假设了 CUDA：

| 前提 | 默认写法 | 换一块芯片时哪里坏 | 怎样换掉 |
|---|---|---|---|
| ① 设备 | 用 `torch.cuda` 设置设备、查显存、建 stream 和 event、录 CUDA Graph | 昇腾上是 `torch.npu`，CUDA Graph 换成 ACL graph | Platform 指定 Worker 类（第四章第 2 节） |
| ② kernel | attention 用 FlashAttention / FlashInfer，常用算子调 `torch.ops._C.*` | 这些库只编译了 CUDA 版本 | Platform 选 Attention Backend、导入自己的算子库，CustomOp 绑定平台的实现（第五章） |
| ③ 通信 | 多卡之间的 all-reduce、all-gather 走 NCCL | 昇腾用 HCCL，Intel XPU 用 XCCL | Platform 指定 Device Communicator（第四章第 3 节） |

Table: 执行路径上默认成立的三个前提

**说明**：这三个前提不是写在某一处的配置，而是散在代码里的默认值。`v1/worker/gpu/` 下的 GPU ModelRunner 里还有 23 处直接写了 `torch.cuda.`，第八章会看到昇腾插件为此做了什么。

### 4. 本篇的边界：总图里哪些模块要换

[《vLLM 整体架构》](/vllm-architecture-overview.html#1-l0-总图三层加一组共用模块)的 L0 总图把 vLLM 分成 Frontend、Engine、Worker 三层，外加各层共用的 VllmConfig、Plugin、Platform 和最下面不属于 vLLM 的依赖。按这张图标出换一块芯片时要换的模块：

![换一块芯片，L0 总图里哪些模块要换：Worker、ModelRunner、Attention Backend、通信库、算子库、PyTorch 与 CUDA、GPU 要换；一部分模型按平台分目录；Platform、Plugin、VllmConfig 是换的入口；Frontend 和 Engine 层不变](/img/in-post/hardware-shapes-platform-layers.svg)

**说明**：

- **要换的都在 Worker 层及以下**：Worker、ModelRunner、Attention Backend，以及最下面的 NCCL、FlashAttention 等算子库、PyTorch 与 CUDA、GPU。
- **Model 只有一部分要换**：大多数模型文件与平台无关，少数为性能按硬件各写一份，见第五章第 4 节。
- **换的入口是共用的三个模块**：Platform 决定用哪个类，Plugin 让实现可以放在主仓库之外，VllmConfig 在启动时由 Platform 检查和改写。
- **Frontend 和 Engine 层一个都不换**：Scheduler、KVCacheManager 和请求的状态机不随芯片变，这正是第二章的原则。

[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html#2-三层对应整体架构里的哪些模块)把一处模型差异分到模型层、运行时层、算子层。硬件差异在这三层里只落在最下面的算子层，以及运行时层里和设备打交道的 Worker；模型层只在少数需要特化的模型上受影响。

### 5. 硬件抽象里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

这一篇的对象少，但「活在哪个进程」和「什么时候定下」特别关键，绝大多数接入故障都是这两列对不上：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 平台对象 `current_platform` | 第一次访问时，探测内置五种和插件后选出 | **每个进程各一份**：API Server、EngineCore 与各 Worker 都要解析一次 | 整个进程 | 核心代码只通过它提问，不直接认芯片 | 第三章 |
| 平台自己的算子库 | `import_kernels()` 导入，注册成 PyTorch 的自定义算子 | 导入它的那个进程 | 整个进程 | 真正在设备上调用它的只有 Worker 进程 | 第五章第 2 节 |
| Attention Backend 的选择结果 | 建模型时每个 attention 层调 `get_attn_backend()`，按平台、head size、dtype 选定 | Worker 进程 | 整个实例 | 只有 attention 层 | 第五章第 1 节 |
| 通信组的平台实现 | 建立并行组时由 `get_device_communicator_cls()` 指定 | 各 Worker 进程 | 整个实例 | 同一组内的 rank | 第四章第 3 节 |
| Worker 与 ModelRunner | `check_and_update_config()` 填 `worker_cls`，Worker 进程启动时实例化 | 各 Worker 进程 | 整个实例 | Executor 只按接口调用 | 第四章第 2 节 |
| 插件的注册入口 | 安装插件包时声明 entry point，每个进程启动时发现 | 每个进程各自加载 | 整个进程 | 平台探测阶段 | 第六章 |
| 「这个配置本平台不支持」的检查结论 | 启动时的配置检查 | 主进程 | 启动期间 | 用户：它决定是提前报错还是跑起来之后性能断崖 | 第九章第 3 节 |

Table: 硬件抽象里的对象及其生命周期

**说明**：

1. **平台对象是「每个进程各一份」而不是「全局一份」**：主进程解析它只为回答配置问题，真正在设备上干活的是 Worker 进程里的那一份。这和[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html#3-接入一个模型时产生的几个对象)里「主进程不 import 模型类」是同一个考虑。
2. **这一列里没有任何对象是「一步」的寿命**，全部在启动时定下、整个实例不变。这正是硬件变化属于**部署级**变化、而不是请求级变化的原因。

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 原则 | 硬件适配不能污染 Serving 核心：反例与原则 |
| 三 | Platform 的解析 | 启动时怎样从内置平台和插件里选出 `current_platform` |
| 四 | Platform 的接口 | 换 Worker、换通信实现、检查配置、回答能力 |
| 五 | kernel 的平台分派 | Attention Backend 的选择、平台算子库、CustomOp、模型的平台目录 |
| 六 | 硬件插件 | entry point、最少要实现的类、主仓库与插件的分工 |
| 七 | 昇腾插件 | 平台识别、Worker 与设备生命周期、Attention Backend、KV Cache、算子、量化、通信 |
| 八 | 插件的边界 | 插件给主仓库打的补丁：打在哪里、为什么、什么时候能删 |
| 九 | 验收 | 五条检查及其在 v0.35.0 上的结果 |
| 十 | 本文小结 | Platform 是边界，不是万能胶 |
| 十一 | 自测 | 6 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、原则：Serving 核心不认芯片

**反例**：假设 Scheduler 需要根据硬件特性决定是否允许某种调度策略，于是代码变成：

```python title="反例：Scheduler 里按硬件分支"
if is_cuda():
    ...
elif is_ascend():
    ...
elif is_rocm():
    ...
```

KV Cache 管理器也出现类似判断：

```python title="反例：KV Cache 管理器里按硬件分支"
if is_cuda():
    allocate_cuda_blocks()
elif is_ascend():
    allocate_npu_blocks()
```

Attention、通信、量化和模型执行路径中也不断加入类似分支。

一开始，这种方式看起来很直接。但随着硬件类型增加，问题会迅速暴露：

- 调度逻辑开始依赖具体设备名称；
- KV Cache 管理器需要理解不同设备的内存模型；
- 模型执行器被迫维护多套硬件分支；
- 每加入一种芯片，都要修改多个核心模块；
- 不同硬件分支之间逐渐产生行为差异；
- 测试矩阵从“功能 × 模型”膨胀为“功能 × 模型 × 芯片”。

最终，Serving 核心不再是一个与硬件无关的调度系统，而变成了各种硬件特殊情况的集合。

因此，硬件适配首先是一条架构原则：

> **硬件适配不能污染上层 Serving 逻辑。**

[《Scheduler》](/scheduler-batch-and-fairness.html)里讲的 Scheduler 关心的是：

- 当前请求需要执行多少 token；
- 当前 batch 还有多少计算预算；
- 哪些请求应该继续 decode；
- 哪些请求应该被抢占或延迟。

[《KV Cache》](/kv-cache-memory-core.html)里讲的 KV Cache Manager 关心的是：

- KV Cache 被划分成多少个 block；
- 哪些 block 已经分配；
- 哪些 block 可以复用；
- prefix cache 是否命中；
- 显存不足时如何回收或换出。

这些模块应该依赖的是抽象能力，而不是具体芯片：

- **Scheduler**
  - 只关心 token 预算、请求状态和执行资源
- **KVCacheManager**
  - 只关心 block、容量、分配和回收
- **Model Executor**
  - 只关心模型层如何执行
- **硬件平台层**
  - 负责设备、算子、通信、数据类型和内存实现

理想的依赖关系如下：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 230}}}%%
%% 图：硬件适配的理想依赖关系：Serving Core 只依赖 Platform 抽象层，CUDA / ROCm / 昇腾 / XPU 在其下各自实现
graph TD
    CORE["<b>vLLM Serving Core</b><br/>只依赖抽象能力，不包含芯片分支<br/>• Scheduler<br/>• KV Cache Manager<br/>• EngineCore"]

    CORE --> PLATFORM

    PLATFORM["<b>Platform 抽象层</b><br/>• 设备能力<br/>• 数据类型<br/>• 通信<br/>• 算子导入<br/>• Attention Backend 选择"]

    PLATFORM --> CUDA
    PLATFORM --> ROCM
    PLATFORM --> ASCEND
    PLATFORM --> XPU

    CUDA["<b>CudaPlatform</b><br/>• CUDA / cuBLAS / FlashAttention<br/>• FlashInfer / Triton"]
    ROCM["<b>RocmPlatform</b><br/>• ROCm / HIP / AITER"]
    ASCEND["<b>NPUPlatform（插件 vllm-ascend）</b><br/>• CANN / torch_npu / HCCL"]
    XPU["<b>XPUPlatform</b><br/>• oneAPI / vllm_xpu_kernels"]

    style CORE fill:#e8f3ff,stroke:#4a90e2
    style PLATFORM fill:#fff4d6,stroke:#d99a00
```

上层只需要提出类似的问题：

- 当前设备是什么类型？
- 支持哪些数据类型？
- 支持 FP8 或其他量化格式吗？
- 使用哪个 Attention Backend？
- 集合通信由哪个实现负责？
- 需要加载哪些平台扩展？

它不应该关心：

- 这是 NVIDIA GPU、AMD GPU，还是昇腾 NPU？
- 底层使用 CUDA、HIP 还是 CANN？
- 具体 kernel 是哪个动态库？
- 通信实现是 NCCL、RCCL（ROCm Communication Collectives Library，AMD 上的 NCCL 移植版）还是 HCCL（Huawei Collective Communication Library，昇腾的集合通信库）？

这些问题应该由平台层回答。

## 三、Platform 的解析：启动时认出当前平台

在 vLLM 中，`Platform`（`vllm/platforms/interface.py`）可以理解为硬件适配的“能力中心”。它不是简单的设备名称包装，而是向上层提供一组相对稳定的能力查询接口。在讲这些接口之前，先看一个进程怎样确定自己的平台。

### 1. 候选全部探测一遍，再选一个

后续代码不到处判断设备类型，而是统一读取：

```python title="统一读取 current_platform"
from vllm.platforms import current_platform
```

`current_platform` 不是导入时就有的变量。`vllm/platforms/__init__.py` 用模块级的 `__getattr__` 拦下第一次访问，那时才去解析：

```python title="vllm/platforms/__init__.py：解析当前平台（节选）"
builtin_platform_plugins = {
    "tpu": tpu_platform_plugin,
    "cuda": cuda_platform_plugin,
    "rocm": rocm_platform_plugin,
    "xpu": xpu_platform_plugin,
    "cpu": cpu_platform_plugin,
}

def resolve_current_platform_cls_qualname() -> str:
    if envs.VLLM_TARGET_DEVICE == "cpu":          # 显式指定 CPU：不再探测别的
        return cpu_platform_plugin()

    platform_plugins = load_plugins_by_group(PLATFORM_PLUGINS_GROUP)   # "vllm.platform_plugins"
    activated_plugins = []
    for name, func in chain(builtin_platform_plugins.items(), platform_plugins.items()):
        if func() is not None:                     # 每个候选都调一遍
            activated_plugins.append(name)
    ...
    if len(activated_oot_plugins) >= 2:
        raise RuntimeError("Only one platform plugin can be activated, ...")
    elif len(activated_oot_plugins) == 1:          # 插件优先
        platform_cls_qualname = platform_plugins[activated_oot_plugins[0]]()
    elif len(activated_builtin_plugins) >= 2:
        raise RuntimeError("Only one platform plugin can be activated, ...")
    elif len(activated_builtin_plugins) == 1:
        platform_cls_qualname = builtin_platform_plugins[activated_builtin_plugins[0]]()
    else:
        platform_cls_qualname = "vllm.platforms.interface.UnspecifiedPlatform"
    return platform_cls_qualname
```

**说明**：

- **每个候选都是一个函数**，返回平台类的全名字符串，或者 `None` 表示「不是我」。内置五个的判断依据：`tpu` 看能否 `import libtpu`；`cuda` 用 NVML 数 GPU；`rocm` 用 `amdsmi` 数 GPU；`xpu` 看 `torch.xpu.is_available()`；`cpu` 看 `VLLM_TARGET_DEVICE`、vLLM 的版本号里有没有 `cpu`、是不是 macOS。
- **函数只返回字符串**，不 import 平台类，更不初始化设备。全部探测完、选定之后，才 `resolve_obj_by_qualname()` import 那一个类并实例化。
- **选择规则**：插件命中就用插件，内置的即使也命中也让位；同一类里命中两个直接报错，不猜。

四台机器上的结果：

![四台机器上平台怎样选出来：只有 cuda 命中用 CudaPlatform；只有昇腾插件命中用 NPUPlatform；cuda 和昇腾插件都命中时插件优先；两个插件都命中报 RuntimeError](/img/in-post/hardware-shapes-platform-resolve.svg)

**说明**：第三列是一台装了 vllm-ascend 的 NVIDIA 服务器。vllm-ascend 的 `register()` 不检查设备，直接返回 `"vllm_ascend.platform.NPUPlatform"`，于是插件命中，CUDA 让位，这台机器会被当成昇腾来用，在 Worker 初始化设备时失败。所以平台插件应该只装在对应的机器上；需要临时禁用时，用 `VLLM_PLUGINS` 环境变量列出允许加载的插件名。

### 2. 每个进程各解析一次

> [!NOTE] Java 经验参照：服务发现，但解析本身有副作用
>
> 「探测几个候选、按规则选一个、结果存成一个全局入口」，形状上就是 ServiceLoader 加一个单例持有者。两处差别需要留意。第一，**解析这件事本身有副作用**：选中之后要 import 平台类，这往往意味着导入该平台的运行时；CUDA 平台的模块一被导入就会加载 `vllm._C_stable_libtorch`，XPU 平台的模块会导入 `vllm_xpu_kernels`。所以「查一下当前是什么平台」这种看起来只读的调用，可能顺带把一堆东西装进当前进程，它在什么时机被第一次调用是有讲究的，不能像读一个配置项那样随手调。第二，**它不是进程间共享的单例**：主进程和每个 Worker 进程各解析一次，各自持有自己那一份；主进程那一份只用来回答配置问题，真正在设备上干活的是 Worker 里的那一份。把它当成「全局一个」来推理，就会在多进程启动顺序上得出错误结论。

延迟到第一次访问才解析还有一个原因，写在 `__getattr__` 的注释里：插件的平台类要 `from vllm.platforms import Platform` 才能继承它，如果导入 `vllm.platforms` 时就解析，插件还没加载，就会选错平台。

所以 `current_platform` 是运行时平台选择的统一出口。它背后可能是内置平台，也可能是通过插件机制注册的 Out-of-Tree 平台，核心代码不需要知道是哪一种。

## 四、Platform 的接口：换类、改配置、查能力

### 1. current_platform 的几条路径

`current_platform` 选定之后，核心代码在不同地方、不同时机向它提问。这些提问构成几条并行的路径：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 248}}}%%
%% 图：current_platform 的五条路径：Attention 选择、平台 kernel 导入、通信、配置检查、Worker / Device 执行
graph TD
    START["vLLM 进程启动"] --> DETECT["第一次访问时探测平台"]
    DETECT --> CP["current_platform"]

    CP --> ATTENTION["Attention 选择路径（第五章）"]
    CP --> KERNEL["平台 kernel 路径（第五章）"]
    CP --> COMM["通信路径（本章第 3 节）"]
    CP --> CONFIG["平台配置检查（本章第 2 节）"]
    CP --> WORKER["Worker / Device 执行路径（本章第 2 节）"]

    ATTENTION --> SELECTOR["get_attn_backend()"]
    SELECTOR --> CONFIG2["AttentionSelectorConfig"]
    CONFIG2 --> PLATFORM_SELECT["current_platform.get_attn_backend_cls()"]
    PLATFORM_SELECT --> BACKEND["<b>Attention Backend</b><br/>• FlashAttention<br/>• FlashInfer<br/>• Triton<br/>• AITER<br/>• AscendAttentionBackend"]

    KERNEL --> IMPORT["import_kernels()"]
    IMPORT --> EXT["<b>平台算子库</b><br/>• CUDA / HIP 编译的 _C 扩展<br/>• vllm_xpu_kernels<br/>• vllm_ascend_C"]

    COMM --> COMM_IMPL["<b>通信实现</b><br/>• CudaCommunicator（NCCL / RCCL）<br/>• XpuCommunicator（XCCL）<br/>• NPUCommunicator（HCCL）"]

    CONFIG --> CHECK["<b>check_and_update_config()</b><br/>• dtype、量化、并行配置检查<br/>• 填 worker_cls"]
    WORKER --> DEVICE["<b>Worker 类</b><br/>• 设备初始化<br/>• 内存管理<br/>• 执行上下文"]
```

Attention 和 kernel 两条路径在第五章讲，本章讲其余三条。`interface.py` 里 `Platform` 有一百多个方法和属性，按作用可以分成三类：

| 类别 | 做什么 | 例子 | 谁在什么时候调用 |
|---|---|---|---|
| 返回类名 | 告诉核心用哪个实现类，返回全名字符串 | `get_attn_backend_cls()`、`get_device_communicator_cls()`、`get_punica_wrapper()`、`get_static_graph_wrapper_cls()`、`get_kv_cache_config_builder_cls()` | 核心在要用的时候调用，再 `resolve_obj_by_qualname()` 导入 |
| 检查和改写配置 | 启动时看一遍配置，不支持的报错或改成支持的值 | `pre_register_and_update()`、`check_and_update_config()`、`verify_quantization()`、`verify_model_arch()` | `VllmConfig` 构造时调用一次 |
| 回答能力 | 回答「有没有」「是多少」 | `supported_dtypes`、`supports_fp8()`、`is_sleep_mode_available()`、`get_device_total_memory()`、`get_device_capability()` | 核心代码在分支处调用 |

Table: Platform 接口的三类方法

返回类名而不是返回对象，是为了让平台模块不必在被问到之前就 import 这些类：Worker 类只在 Worker 进程里导入，主进程永远不碰它。

下图是这几条路径对应的方法：

![current_platform 的多路派发](/img/in-post/hardware-abstraction-platform-dispatch.svg)

### 2. 换 Worker：在配置检查里填 worker_cls

前提 ①（设备）由 Worker 承担：设备初始化、显存统计、建 ModelRunner、执行模型都在 Worker 里。平台不提供 `get_worker_cls()` 这样的方法，而是在 `check_and_update_config()` 里把 `parallel_config.worker_cls` 从 `"auto"` 改成自己的类名：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.check_and_update_config（节选）"
@classmethod
def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if parallel_config.worker_cls == "auto":
        parallel_config.worker_cls = "vllm.v1.worker.gpu_worker.Worker"
    ...
```

**说明**：

- **调用时机**：`VllmConfig` 构造的最后阶段（`vllm/config/vllm.py`），在主进程里，比任何 Worker 进程都早。
- **使用者**：Worker 进程启动时，`WorkerWrapperBase.init_worker()`（`vllm/v1/worker/worker_base.py`）按 `worker_cls` 导入类并实例化。在这之前它还调一次 `current_platform.register_triton_kernel_overrides()`，让平台有机会在任何 kernel 启动前换掉核心用到的 Triton kernel。
- **只在 `"auto"` 时改**：用户用 `--worker-cls` 显式指定的类不会被覆盖。

这个函数同时是平台改配置的地方。不支持的选项在这里报错或改掉，第九章第 3 节的「提前失败」就靠它。

把这几条路径落到 v0.35.0 的内置平台和 vllm-ascend 上，每个扩展点分别由谁实现，可以对照下表（Attention 一列只列 `get_attn_backend_cls()` 最常返回的几种）：

| 后端 | Platform 类 | Worker / ModelRunner | Attention Backend | `import_kernels()` 加载 | Device Communicator |
|---|---|---|---|---|---|
| CUDA | `CudaPlatform`（`cuda.py`，按 <span class="inline-tip" data-tip="NVIDIA Management Library：查询 GPU 状态与拓扑的管理库">NVML</span> 可用性选 `NvmlCudaPlatform` / `NonNvmlCudaPlatform`） | `gpu_worker.Worker` + `GPUModelRunner`（`v1/worker/gpu/model_runner.py`） | FlashAttention / FlashInfer / Triton 等，按 compute capability 与配置排优先级 | `_C_stable_libtorch`、`_moe_C_stable_libtorch` | `CudaCommunicator`（NCCL） |
| ROCm | `RocmPlatform`（`rocm.py`） | 复用 `gpu_worker.Worker` + `GPUModelRunner` | `ROCM_ATTN` / `ROCM_AITER_FA` / `ROCM_AITER_UNIFIED_ATTN` / `TRITON_ATTN` 等 | `_C`、`_moe_C_stable_libtorch`，再加 `_rocm_C` | 复用 `CudaCommunicator`（底层为 RCCL） |
| CPU | `CpuPlatform`（`cpu.py`；AMD Zen 且装了 zentorch 时用子类 `ZenCpuPlatform`） | `CPUWorker` + `CPUModelRunner`（`v1/worker/cpu/`） | `CPU_ATTN`；MLA 模型用 `CPU_MLA` / `AMX_MLA` | `_C`（按 AVX2 / AVX512 选库） | `CpuCommunicator` |
| XPU | `XPUPlatform`（`xpu.py`） | `XPUWorker` + `XPUModelRunner` | `FLASH_ATTN` / `TRITON_ATTN` 等；MLA 用 `FLASH_ATTN_MLA` / `TRITON_MLA` | 平台模块开头导入独立包 `vllm_xpu_kernels`；`import_kernels()` 只导入 `_moe_C` | `XpuCommunicator`（XCCL） |
| TPU | `TpuPlatform`，由独立包 `tpu_inference` 提供，主仓库 `tpu.py` 只做转发 import | 由 `tpu_inference` 提供 | 由 `tpu_inference` 提供 | 无 `_C` 扩展 | 由 `tpu_inference` 提供 |
| 插件 vllm-ascend | 经 `vllm.platform_plugins` entry point 注册的 `NPUPlatform` | `NPUWorker` + `NPUModelRunner`，分别继承 GPU 的两个类 | `AscendAttentionBackend`、`AscendMLABackend` 等，查表选（第七章第 3 节） | 自己的 `vllm_ascend_C`，延迟到 Worker 里加载；算子靠 `register_oot` 整类替换 | `NPUCommunicator`（HCCL） |

Table: 内置平台与 vllm-ascend 在各扩展点的实现

**说明**：

- ROCm 与 CUDA 共用 Worker、ModelRunner 和 Communicator，差异只落在 Platform 与 kernel 两层。这是“上层稳定、底层替换”做得最彻底的一对。
- TPU 实际上走的是和插件相同的路径：主仓库只保留一个转发用的 `tpu.py`，真正的实现在 `tpu_inference` 包里。这也说明第六章要讲的 Out-of-Tree 机制并不只是给第三方厂商用的。
- vllm-ascend 的 Worker 和 ModelRunner 都继承 GPU 的版本，只重写和设备有关的方法。复用多，就要跟着 GPU 版本的内部细节走，第八章会看到这件事的代价。

### 3. 换通信：返回 Device Communicator 的类名

前提 ③（通信）由 Device Communicator 承担。建立并行组时，`GroupCoordinator`（`vllm/distributed/parallel_state.py`）向平台要类名：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.get_device_communicator_cls"
@classmethod
def get_device_communicator_cls(cls) -> str:
    return (
        "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"
    )
```

不同硬件平台分别对接：

- NVIDIA GPU：→ `CudaCommunicator` → NCCL
- AMD GPU：→ 复用 `CudaCommunicator` → RCCL
- 昇腾 NPU：→ `NPUCommunicator` → HCCL
- Intel XPU：→ `XpuCommunicator` → XCCL

Serving 核心和模型层只调用 `tensor_model_parallel_all_reduce(x)` 这样的函数，不知道底下是哪个通信库。

Device Communicator 之外，进程组本身的 backend 名也来自平台：`Platform.dist_backend` 属性，CUDA 是 `"nccl"`，XPU 是 `"xccl"`，Worker 初始化分布式环境时把它传给 `torch.distributed`。

### 4. 查能力：核心只问「有没有」

第三类方法让核心代码在必要的分支处问能力，而不是问芯片。例如：

```python title="平台能力的查询"
current_platform.supports_fp8()               # 能不能用 FP8
current_platform.is_sleep_mode_available()    # 能不能释放显存进入 sleep
current_platform.get_device_total_memory()    # 总显存
current_platform.supported_dtypes             # 支持的数据类型
current_platform.verify_quantization("awq")   # 不支持就抛 ValueError
```

能力问不出来的时候，核心代码就会写成 `if current_platform.is_cuda():`。这样的判断有多少、落在哪里，第九章第 1 节去数。

## 五、kernel 的平台分派：Attention Backend、CustomOp 与模型目录

前提 ②（kernel）比 ① 和 ③ 复杂：Worker 和通信各是一个类，换掉就行；kernel 散在模型的每一层里，attention、线性层、归一化、激活函数、MoE 各有各的实现。vLLM 用四条路径来换。

### 1. Attention Backend：平台按条件选一个

每个 attention 层在构造时调用 `get_attn_backend()`（`vllm/v1/attention/selector.py`），把 head size、dtype、KV Cache 的 dtype、是否 MLA、是否 sliding window 等打包成 `AttentionSelectorConfig`，交给平台：

```python title="vllm/v1/attention/selector.py：_cached_get_attn_backend（节选）"
attention_cls = current_platform.get_attn_backend_cls(
    backend,                                   # 用户 --attention-backend 指定的，或 None
    attn_selector_config=attn_selector_config,
    num_heads=num_heads,
)
backend = resolve_obj_by_qualname(attention_cls)
```

平台在选择 Attention Backend 时，可能需要综合判断：

- 设备类型；
- GPU compute capability 或 NPU 型号；
- head size；
- query 和 KV 的数据类型；
- KV Cache 的数据类型；
- 是否使用 MLA；
- 是否启用 sliding window；
- 是否是多模态的双向 attention；
- prefill 和 decode 的执行模式；
- 当前硬件是否存在对应 kernel。

CUDA 平台的做法是一张优先级表加逐个校验：

```python title="vllm/platforms/cuda.py：非 MLA 模型的优先级表与选择（节选）"
def _get_backend_priorities(use_mla, device_capability, ..., use_non_causal, use_mm_prefix):
    if use_mla:
        ...  # MLA 另有一张表，按 capability 10.x / 12.x / 其他分
    if device_capability.major == 10 and not use_non_causal:   # B200 等，causal
        return [*([TRITON_FLASHINFER] if use_mm_prefix else []),
                FLASHINFER, FLASH_ATTN, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT]
    return [*([TRITON_FLASH_ATTN] if device_capability.major == 9 and use_mm_prefix else []),
            FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT]   # 含 H100

# CudaPlatformBase.get_valid_backends：
for priority, backend in enumerate(backend_priorities):
    invalid_reasons_i = backend.get_class().validate_configuration(
        device_capability=device_capability, **attn_selector_config._asdict())
    if invalid_reasons_i:          # head size、dtype、kv_cache_dtype、block size 等不支持
        invalid_reasons[backend] = (priority, invalid_reasons_i)
    else:
        valid_backends_priorities.append(_BackendCandidate(backend_class, backend, priority))
# get_attn_backend_cls 在合法的候选里取优先级最高的；一个都没有时，把各自的原因一起报出来
```

H100 上的文本模型，默认顺序是 FlashAttention 第一、FlashInfer 第二；只有 compute capability 10.x 上的 causal attention 才把 FlashInfer 排在最前。排在前面的后端校验不过，就轮到下一个。例如 `--kv-cache-dtype fp8_e5m2`：FlashAttention 的 `supported_kv_cache_dtypes` 只有 `auto`、`float16`、`bfloat16`、`fp8`、`fp8_e4m3`，校验不过；FlashInfer 支持 `fp8_e5m2`，于是选中 FlashInfer。被拒的原因都记在 `invalid_reasons` 里，全部不合法时报错信息逐个列出。

这并不意味着所有平台都必须把选择逻辑写成同样的形式。XPU 和 CPU 平台用的是一串 `if`；昇腾插件用一张以 `(是否 MLA, 是否稀疏, 是否压缩)` 为键的表（第七章第 3 节）。接口只约定输入和输出：给一份 `AttentionSelectorConfig`，返回一个类名。

### 2. 平台算子库：import_kernels()

并不是所有底层算子都需要经过 Attention Backend。平台可以直接加载自己的 C++、CUDA、HIP 或 CANN 扩展：

```python title="vllm/platforms/cuda.py：CudaPlatformBase.import_kernels"
@classmethod
def import_kernels(cls) -> None:
    """Import CUDA kernel extensions (_C_stable_libtorch)."""
    try:
        import vllm._C_stable_libtorch  # noqa: F401
    except ImportError as e:
        logger.warning_once(
            "Failed to import from vllm._C_stable_libtorch: %s", repr(e)
        )
    with contextlib.suppress(ImportError):
        import vllm._moe_C_stable_libtorch  # noqa: F401
```

这些扩展可能包含：

- MoE 相关算子；
- 量化相关算子；
- RMSNorm、RoPE 等基础算子；
- GEMM 或矩阵乘法优化；
- 自定义通信算子；
- 平台专用的运行时扩展。

`import` 一个扩展模块，模块里的 `TORCH_LIBRARY` 注册就会把 `torch.ops._C.silu_and_mul` 这样的符号装进 PyTorch。调用 `import_kernels()` 的是 `vllm/_custom_ops.py`、`vllm/kernels/vllm_c.py` 这些包装模块的开头，谁第一次被导入，谁就触发加载。

### 3. CustomOp：构造时绑定一个 forward

`import_kernels()` 只解决“把 `torch.ops._C.*` 这些符号装进进程”，还没有回答另一个问题：模型层里的一次 `SiluAndMul()(x)`，到底怎么走到不同平台的实现？这一步由 `vllm/model_executor/custom_op.py` 里的 `CustomOp` 基类负责。它的分派不是每次 forward 时做 `if is_cuda()`，而是在构造时一次性完成：先看插件有没有用 `CustomOp.register_oot` 把整个算子类换掉；再由 `dispatch_forward()` 根据 `current_platform` 选定一个 `forward_*` 方法，绑定到 `self._forward_method`，之后 `forward()` 只是转调它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：CustomOp 的分派：构造时先查插件整类替换，再按 current_platform 一次性绑定 forward 实现
flowchart TB
    NEW["<b>算子构造</b><br/>• 模型层构造算子实例，如 SiluAndMul()<br/>• CustomOp.__new__ 查 op_registry_oot"]
    OOTCLS["<b>整类替换</b><br/>改为实例化插件用 register_oot 注册的替代类，如 AscendSiluAndMul"]
    INIT["<b>__init__ → dispatch_forward()</b><br/>• 算子被禁用时绑定 forward_native<br/>• 否则按平台绑定，结果存进 self._forward_method"]
    PLAT{"current_platform 是哪一种？"}
    HIP["<b>is_rocm → forward_hip</b><br/>未重写时默认转调 forward_cuda"]
    OTHERS["<b>is_cpu / is_tpu / is_xpu / is_out_of_tree</b><br/>• → forward_cpu / _tpu / _xpu / _oot<br/>• 未重写时默认转调 forward_native"]
    CUDA["<b>其余 → forward_cuda</b><br/>• 调用 torch.ops._C.silu_and_mul<br/>• _C 扩展由 import_kernels() 加载"]
    NATIVE["<b>forward_native</b><br/>纯 PyTorch 实现"]

    NEW -->|"未注册"| INIT
    NEW -->|"已注册"| OOTCLS
    OOTCLS --> INIT
    INIT --> PLAT
    PLAT --> HIP
    PLAT --> OTHERS
    PLAT --> CUDA
    HIP -.->|"默认"| CUDA
    OTHERS -.->|"默认"| NATIVE

    classDef core fill:#e8f3ff,stroke:#4a90e2;
    classDef plugin fill:#fff4d6,stroke:#d99a00;
    classDef kern fill:#e8f8ee,stroke:#4a9c68;
    class NEW,INIT,PLAT core;
    class OOTCLS plugin;
    class CUDA,HIP kern;
```

**说明**：

- **默认实现**：`forward_hip` 默认直接转调 `forward_cuda`，因为 vLLM 假设 HIP 编译出的 `_C` 扩展与 CUDA 版本接口相同；`forward_cpu` / `forward_tpu` / `forward_xpu` / `forward_oot` 默认都退回 `forward_native`，也就是“没有专用 kernel 就用纯 PyTorch 跑”。各平台只需要重写自己有专用实现的那一个方法：以 `SiluAndMul` 为例，`forward_xpu` 被重写为转调 `forward_cuda`（XPU 的 `vllm_xpu_kernels` 也提供了 `_C`），`forward_cpu` 只在 PowerPC 上走 `_C`、其余架构走 native。
- **插件的两种介入方式**：粗粒度的 `register_oot` 整类替换，或者细粒度地只实现 `forward_oot`。vllm-ascend 两种一起用：`AscendSiluAndMul` 继承 `SiluAndMul`，用 `register_oot` 替换它，类里只重写 `forward_oot`，调用 `torch_npu.npu_swiglu(x)`。这两个钩子都在主仓库里，插件不必改 `dispatch_forward()`。
- **算子是否启用**：由 `compilation_config.custom_ops` 控制，禁用时一律走 `forward_native`，让 `torch.compile` 有机会把它和相邻算子融合。这个开关与 `CustomOp.register` 的登记方式属于模型的算子层，在[《模型形态的扩展》第五章第 1 节](/model-shapes-registration-kv-specs-and-kernels.html#1-三个入口)里讲；本篇只关心启用时按平台选哪个方法。

### 4. 模型目录：少数模型按平台各写一份

前三条路径换的都是单个算子。还有一类差异换不了算子：为了性能，有些模型的整份实现要按硬件重写，例如把几层融合成一个 kernel、用硬件特有的图捕获方式。v0.35.0 把这些模型放在 `vllm/models/<模型>/` 下，按平台分子目录：

| 子目录 | 有它的模型数 | 例子 |
|---|---:|---|
| `nvidia/` | 20 | 几乎每个模型都有 |
| `amd/` | 16 | `kimi_k3`、`qwen3_5`、`deepseek_v4` |
| `xpu/` | 2 | `qwen3_5`、`deepseek_v4` |
| `cpu/` | 1 | `deepseek_v4` |
| `common/` | 17 | 各平台共用的部分 |

Table: vllm/models 下各模型的平台子目录（v0.35.0，共 21 个模型目录）

选哪一份由模型包的 `__init__.py` 按 `current_platform` 决定，入口名不变，注册表照常按架构名找到它；Qwen3.5 的例子和「为什么要按硬件各写一份」见[《模型形态的扩展》第六章第 2 节](/model-shapes-registration-kv-specs-and-kernels.html#2-例子qwen35-按硬件各写一份)。从平台这一侧看，要注意两点：

- **判断在模型包的入口，不在 Serving 核心里**：这里会出现 `is_cuda()`、`is_xpu()`，但每个平台走哪一份是明确列出来的，第九章第 1 节数到的判断有一部分就在这里。
- **插件平台默认走通用实现**：昇腾这样的插件平台落到最后的分支，用 `vllm/model_executor/models/` 下的通用实现；插件要更快的版本，就自己注册模型类（vllm-ascend 的 `vllm.general_plugins` 里有一个 `register_model`）。

### 5. 为什么 Attention 要单独做选择

Attention 之所以单独做一层选择，不只是因为它名字特殊，而是因为它同时具备三个特点：

1. **计算量大**：Attention 是推理性能的关键组成部分；
2. **硬件敏感**：不同设备对矩阵乘法、稀疏访问、KV Cache 读取的优化方式不同；
3. **场景复杂**：prefill、decode、paged KV Cache、MLA、不同 head size 和不同数据类型，都可能影响最优实现。

因此，Attention 往往需要根据运行配置动态选择后端。例如，同一块 H100 上：

- **BF16、常见 head size**：FlashAttention
- **KV Cache 用 `fp8_e5m2`**：FlashAttention 校验不过，换成 FlashInfer
- **多模态的双向 attention**：排在最前的是 `TRITON_FLASH_ATTN`
- **特殊模型结构或前面都不满足**：Triton 或 FlexAttention

而 RMSNorm、RoPE 等算子，平台通常只有一份实现，`CustomOp` 在构造时按平台绑定就够了，不需要像 Attention 一样根据大量运行时条件选择。

所以，Attention 的选择可以看作：

> **性能关键路径上的动态决策机制。**

而 `import_kernels()` 和 `CustomOp` 更像是：

> **平台级实现的加载和绑定机制。**

两者都属于硬件适配，但解决的问题不同。

## 六、硬件插件：实现放在主仓库之外

如果每接入一种硬件，都必须修改 vLLM 主仓库，那么硬件生态很容易受到两个问题限制：

- 主仓库需要长期维护大量平台代码；
- 硬件厂商无法独立发布适配版本。

因此，vLLM 支持 Out-of-Tree（OOT，树外）适配：

> **主仓库提供稳定的扩展接口，第三方通过独立包实现具体平台。**

以昇腾为例，适配包独立维护在 vllm-ascend 中，而不是把所有 CANN 相关代码直接放入 vLLM 主仓库：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：Out-of-Tree 插件架构：vllm-ascend 依赖 vLLM 主仓库的 Platform 接口与 CANN 运行时
graph LR
    VLLM["<b>vLLM 主仓库</b><br/>Serving Core + Platform 接口"]
    PLUGIN["<b>vllm-ascend</b><br/>NPUPlatform + NPUWorker + Attention Backend"]
    CANN["<b>CANN / torch_npu / HCCL</b><br/>昇腾运行时与算子库"]
    USER["用户部署环境"]

    USER --> VLLM
    USER --> PLUGIN
    PLUGIN --> VLLM
    PLUGIN --> CANN

    style VLLM fill:#e8f3ff,stroke:#4a90e2
    style PLUGIN fill:#fff4d6,stroke:#d99a00
    style CANN fill:#f3e8ff,stroke:#8a5cc7
```

### 1. 用 entry point 登记

插件用 Python 包的标准 entry point 机制告诉 vLLM 自己在哪。vllm-ascend 的 `setup.py`：

```python title="vllm-ascend：setup.py 里的 entry_points"
entry_points={
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
},
```

```python title="vllm_ascend/__init__.py：register"
def register():
    """Register the NPU platform."""

    return "vllm_ascend.platform.NPUPlatform"
```

**说明**：

- **两个组的用途不同**：`vllm.platform_plugins` 组的函数在第三章的探测里被调用，返回平台类名或 `None`；`vllm.general_plugins` 组的函数在每个进程启动时各调用一次，用来注册 KV connector、模型加载器、模型类等，不参与平台选择。vLLM 还有只在 API Server 进程加载的组，例如 `vllm.io_processor_plugins`、`vllm.stat_logger_plugins`。
- **会被调用多次**：每个进程都要加载一次插件（`vllm/plugins/__init__.py`），所以插件函数必须能重复调用。vllm-ascend 用模块级的标志 `_GLOBAL_PATCH_APPLIED` 保证补丁只打一次。
- **`VLLM_PLUGINS`** 环境变量可以列出允许加载的插件名，不设时全部加载。

### 2. 最少要实现哪些类

官方文档 `docs/design/plugin_system.md` 列出了平台插件至少要实现的部分：

| 要实现的 | 继承自 | 最少要有的 |
|---|---|---|
| 平台类 | `vllm.platforms.interface.Platform` | `_enum = PlatformEnum.OOT`；`device_type`、`device_name`；`check_and_update_config()`，最重要的是在这里填 `worker_cls`；`get_attn_backend_cls()`；`get_device_communicator_cls()` |
| Worker | `WorkerBase` | `init_device`、`initialize_cache`、`load_model`、`get_kv_cache_layer_configs`、`determine_available_memory`、`initialize_from_config`、`execute_model`；sleep mode、图模式、投机解码、LoRA、DP 各对应一组可选方法 |
| Attention Backend | `AttentionBackend` | 能读写 vLLM 的分页 KV Cache 的 attention 实现 |
| Device Communicator | `DeviceCommunicatorBase` | all-reduce、all-gather 等集合通信 |
| 自定义算子（可选） | `CustomOp` | 用 `register_oot` 替换性能关键的算子；其余算子退回 PyTorch 实现也能跑 |

Table: 平台插件至少要实现的部分（vLLM v0.35.0 `docs/design/plugin_system.md`）

此外还有一组可选的扩展点：MoE 后端（`get_moe_backends()`）、Triton kernel 替换（`register_triton_kernel_overrides()`）、KV Cache 的分组与布局（`get_kv_cache_config_builder_cls()`）、图捕获的类与档位（`get_static_graph_wrapper_cls()`、`get_*_cudagraph_capture_grid()`）、EPLB 的策略与通信（`check_and_update_eplb_config()`）、LoRA（`get_punica_wrapper()`）。

### 3. 主仓库与插件的分工

| 能力 | vLLM 主仓库提供 | 昇腾插件实现 |
|---|---|---|
| 平台抽象 | `Platform` 接口和平台注册机制 | `NPUPlatform` |
| 模型接口 | 标准模型执行接口 | 尽量复用标准模型实现，少数模型自己注册 |
| Attention | `AttentionBackend` 抽象和选择入口 | `AscendAttentionBackend` 等，调用 CANN 的 attention 算子 |
| Worker | Worker 基类和执行生命周期 | `NPUWorker`：NPU 设备初始化、执行和内存管理 |
| Kernel | `CustomOp`、`import_kernels()` 约定 | `vllm_ascend_C` 自定义算子、`torch_npu` 算子 |
| 通信 | 分布式和 Device Communicator 抽象 | `NPUCommunicator`（HCCL） |
| 数据类型 | 配置和能力查询接口 | NPU 支持的数据类型与限制 |
| 量化 | 量化配置和模型接口 | 昇腾量化方法与权重转换 |
| 内存 | KV Cache 抽象和缓存管理流程 | NPU 内存分配、KV Cache 分组与布局 |
| 配置检查 | 通用配置校验入口 | NPU 特有约束和兼容性检查 |

Table: vLLM 主仓库与昇腾插件的分工

因此，“接入昇腾”绝不是简单地把：

```python title="接入昇腾不是加一个 if"
if device == "npu":
    ...
```

添加到几个文件里。一个真正可用的昇腾后端，需要完成下一章的七项工作。

## 七、昇腾插件：七项能力各由哪个类实现

vllm-ascend v0.35.0rc1 配套 vLLM v0.35.0，支持 Atlas 800I A2 / A3、Atlas 300I Duo、950 系列，要求 CANN 9.2.1 以上。下表是七项能力在插件里的实现，后面七节逐项展开：

| 能力 | vLLM 的接口 | vllm-ascend 的实现 | 位置 |
|---|---|---|---|
| 平台识别与注册 | `vllm.platform_plugins`、`Platform` | `register()` 返回类名；`NPUPlatform` 重写了 40 多个方法 | `__init__.py`、`platform.py` |
| Worker 与设备生命周期 | `WorkerBase`、`worker_cls` | `NPUWorker` 继承 `gpu_worker.Worker`；`NPUModelRunner` 继承 `GPUModelRunner` | `worker/worker.py`、`worker/v2/model_runner.py` |
| Attention Backend | `AttentionBackend`、`get_attn_backend_cls()` | `AscendAttentionBackend`、`AscendMLABackend`、`AscendSFABackend`、`AscendDSABackend` 等 | `attention/` |
| KV Cache 与内存管理 | `get_kv_cache_config_builder_cls()`、`CuMemAllocator` | `AscendKVCacheConfigBuilder`；sleep mode 用 `CaMemAllocator` | `core/`、`device_allocator/camem.py` |
| 基础算子 | `CustomOp.register_oot`、`import_kernels()` | `REGISTERED_ASCEND_OPS` 里 30 多个替代类；`vllm_ascend_C` | `ops/`、`utils.py` |
| 量化 | `supported_quantization`、`register_quantization_config` | 6 种方法，如 `AscendModelSlimConfig`、`AscendFp8Config` | `quantization/` |
| 分布式通信 | `get_device_communicator_cls()` | `NPUCommunicator`；进程组用 `"hccl"` | `distributed/device_communicators/` |

Table: 昇腾适配的七项能力与 vllm-ascend 的实现（v0.35.0rc1）

除了这七项，`NPUPlatform` 还换掉了图捕获（`ACLGraphWrapper`）、编译后端（`AscendCompiler`）、LoRA 的 kernel 包装（`PunicaWrapperNPU`）和 Triton kernel。

### 1. 平台识别与注册

平台对象需要提供基础信息：

```python title="vllm_ascend/platform.py：NPUPlatform 的基础信息（节选）"
class NPUPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "npu"
    device_type: str = "npu"
    simple_compile_backend: str = "eager"  # Disable torch.compile()
    ray_device_key: str = "NPU"
    device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
    dispatch_key: str = "PrivateUse1"
    supported_quantization: list[str] = [
        ASCEND_QUANTIZATION_METHOD, COMPRESSED_TENSORS_METHOD, FP8_METHOD,
        "deepseek_v4_fp8", "modelopt_mxfp8", "mxfp8",
    ]
```

但平台识别并不等于适配完成。它还需要解决：

- 如何检测 NPU 是否可用；
- 如何读取设备数量；
- 如何设置当前设备；
- 如何初始化 CANN 运行时；
- 如何让分布式进程看到正确的设备（`ASCEND_RT_VISIBLE_DEVICES`）；
- 如何让 vLLM 在启动时加载正确的插件。

启动阶段的时序：

```mermaid
%% 图：平台识别与注册的启动时序：每个进程第一次访问 current_platform 时探测，vllm-ascend 的 register() 只返回类名，NPU 运行时到 Worker 的 init_device() 才初始化
sequenceDiagram
    participant Proc as 任一 vLLM 进程
    participant Plat as vllm.platforms
    participant EP as entry point（importlib.metadata）
    participant Probe as 内置探测函数
    participant Asc as vllm_ascend.register
    participant W as NPUWorker（只在 Worker 进程）

    Proc->>Plat: 第一次访问 current_platform
    Plat->>EP: 读 vllm.platform_plugins 组，加载 register 函数
    Plat->>Probe: tpu、cuda、rocm、xpu、cpu 各探测一次
    Probe-->>Plat: 都返回 None
    Plat->>Asc: 调用 register()
    Asc-->>Plat: "vllm_ascend.platform.NPUPlatform"
    Plat->>Plat: 只有一个插件命中：import 这个类并实例化
    Plat-->>Proc: current_platform = NPUPlatform()
    Proc->>Plat: 构造 VllmConfig 时调用 check_and_update_config()
    Note over Proc,Plat: 填 worker_cls = "vllm_ascend.worker.worker.NPUWorker"
    Proc->>W: Worker 进程按 worker_cls 实例化
    W->>W: init_device()：torch.npu.set_device()，初始化 HCCL
```

> **平台注册只解决“让系统看见这个硬件”，不代表底层算子、通信和模型执行都已经可用。**

注册函数之所以只返回字符串、不初始化设备，有一个具体原因：`NPUPlatform.import_kernels()` 的注释写明，过早导入 `vllm_ascend_C` 会让 `ASCEND_RT_VISIBLE_DEVICES` 在运行时初始化时失效，所以自定义算子延迟到 Worker 里加载。

### 2. Worker 与设备生命周期

Serving 核心不直接操作每一种硬件的底层运行时，而是通过 Worker 负责：

- 设备初始化；
- 设备上下文建立；
- 模型加载；
- 权重搬运；
- 内存统计；
- 执行请求；
- 设备同步；
- 进程退出时资源释放。

`NPUWorker` 把这些流程映射到 NPU 和 CANN 的运行时上：

1. `__init__`：打 Worker 侧补丁（第八章）、注册昇腾算子、读昇腾配置，再调用父类 `gpu_worker.Worker.__init__`
2. `init_device()`：`torch.npu.set_device()`；记录显存快照，检查空闲显存够不够 `gpu_memory_utilization`；用 `"hccl"` 初始化分布式环境；建 `NPUModelRunner`
3. `load_model()`：把权重加载到 NPU
4. `determine_available_memory()`：profile 一次，算出 KV Cache 能用多少
5. `initialize_from_config()`：按 `KVCacheConfig` 分配 NPU 上的 KV Cache
6. `compile_or_warm_up_model()`：预热，录 ACL graph
7. `execute_model()` / `sample_tokens()`：每一步执行模型、采样
8. `sleep()` / `wake_up()`、`shutdown()`：释放和恢复显存、退出时清理

这里最容易被低估的是“错误处理”和“同步语义”。不同设备的执行可能是异步的，算子错误也可能延迟到同步点才暴露。因此，Worker 不能只完成基本的 `forward()` 调用，还需要适配：

- 设备同步方式；
- 异步执行异常；
- 内存不足错误；
- 设备复位或上下文失效；
- 多进程下的设备隔离；
- 进程退出时的资源清理。

`NPUWorker` 里对应的例子：开启容错时用 `torch.npu.set_op_timeout_ms()` 给算子设超时；DP 场景下按 `dp_local_rank × (TP × PP)` 重新计算本进程绑定的卡号，避免多个 DP 组抢同一张卡。

### 3. Attention Backend

Attention 通常是昇腾适配中最关键的部分之一。一个昇腾的 Attention Backend 至少需要回答：

- 使用哪一种 CANN attention 算子；
- 输入张量布局是什么；
- Q、K、V 的数据类型是什么；
- KV Cache 的布局如何组织；
- 如何支持分页 KV Cache；
- prefill 和 decode 是否使用不同 kernel；
- 是否支持 sliding window；
- 是否支持 MLA 或其他特殊 attention 结构；
- 不同 head size 是否都能运行；
- 不支持的配置如何回退。

`NPUPlatform.get_attn_backend_cls()` 不用优先级表，而是查表：

```python title="vllm_ascend/platform.py：NPUPlatform._select_attn_backend_cls（节选）"
backend_map = {
    (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
    (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
    (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
    (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
}
# 键是 (是否 MLA, 是否稀疏 attention, 是否压缩)；满足条件时先选 FlashAttention 类的后端
return backend_map[backend_key]
```

选完之后，它再单独检查一项：所选后端支不支持用户设的 `kv_cache_dtype`，不支持就在启动时报错，并列出支持的取值。

调用路径是：

1. attention 层
2. `AscendAttentionBackendImpl.forward()`
3. 按 prefill、decode 等状态选择 CANN 算子，如 `torch_npu.npu_fused_infer_attention_score`、`torch_npu._npu_paged_attention`
4. NPU kernel

Attention Backend 并不是只实现一个数学公式。它必须适配 vLLM 的运行时语义：

1. 请求调度结果
2. attention metadata（`AscendAttentionMetadataBuilder` 构造 `AscendMetadata`）
3. block table 与 KV Cache 位置
4. prefill 或 decode
5. 设备专用的 attention kernel

如果平台只实现了一个能够计算 attention 的算子，但不能正确理解 vLLM 的 KV Cache 块布局，那么它仍然不能作为完整的 vLLM Attention Backend 使用。

### 4. KV Cache 与内存管理

vLLM 的 KV Cache 管理器保持平台无关，它负责的是逻辑块：块 0、块 1、块 2……但这些块最终如何落到 NPU 内存上，需要平台和 Worker 共同完成。用一个缩小的例子看这件事：

![同一份 block_ids 落到两种设备的 KV 池：调度器只给出块号 5 和 2；Worker 算出槽位 20 到 23、8 到 10；GPU 与 NPU 上的位置相同，张量所在设备、索引的整数类型和读写它的 kernel 不同](/img/in-post/hardware-shapes-platform-blocks.svg)

**说明**：

- **调度器一侧**：r1 的 7 个 token 占块 5 和块 2，调度器只知道这两个编号，换芯片时这一层一行也不改。
- **Worker 一侧**：第 i 个 token 的槽位是 `block_ids[i // 4] × 4 + i % 4`，前 4 个落在 20 到 23，后 3 个落在 8 到 10。这个计算两种设备上相同。
- **不同的只有三处**：KV 张量分配在哪个设备上；槽位索引的整数类型，vLLM 用 int64，昇腾的算子要 int32；读写它的是哪个 kernel。AscendAttentionBackend 的 KV 形状 `(2, num_blocks, block_size, num_kv_heads, head_size)` 和 FlashAttention 一样。

昇腾适配需要处理：

- NPU 内存容量查询；
- KV Cache 块大小：不指定时昇腾设成 128，vLLM 在 CUDA 上默认 64；
- Cache Tensor 的创建、数据类型和布局；
- block table 到设备张量的映射，即上图的 int32 槽位；
- KV Cache 的分组：`AscendKVCacheConfigBuilder` 继承默认的分组逻辑，给 DSpark 等草稿模型的 KV 单独分池；
- 内存池或缓存分配器：sleep mode 要能整块释放和恢复，`CaMemAllocator` 继承 vLLM 的 `CuMemAllocator`，底层换成 CANN 的接口；
- 多卡场景下的内存隔离。

理想的分层是 KV Cache Manager → Worker → NPU Memory Allocator → Attention Kernel，各层只认识相邻一层。关键点在于：

> **KV Cache Manager 不应该知道昇腾的内存 API；昇腾 Worker 也不应该重新实现一套 KV Cache 调度逻辑。**

如果这两个层次混在一起，未来接入另一种 NPU 时，就会再次出现核心逻辑复制。

### 5. 基础算子与自定义 kernel

完整的模型执行不仅包含 attention，还包括大量基础算子：

- RMSNorm；
- LayerNorm；
- RoPE；
- SiLU、GELU 等激活函数；
- Linear / GEMM；
- 量化；
- MoE Router；
- Top-k；
- Expert 执行；
- Logits 计算；
- 采样前后的数据处理。

这些算子可能来自：

1. CANN 已有算子；
2. `torch_npu` 提供的 PyTorch NPU 算子；
3. vLLM 通用实现（`forward_native`）；
4. 昇腾自定义算子（`vllm_ascend_C`）；
5. 针对特定模型或数据类型优化的专用 kernel。

vllm-ascend 在 Worker 初始化时调用 `register_ascend_customop()`，把一张表里的替代类逐个注册：

```python title="vllm_ascend/utils.py：register_ascend_customop（节选）"
REGISTERED_ASCEND_OPS = {
    "QuickGELU": AscendQuickGELU,
    "SiluAndMul": AscendSiluAndMul,
    "RotaryEmbedding": AscendRotaryEmbedding,
    "ColumnParallelLinear": AscendColumnParallelLinear,
    "RMSNorm": AscendRMSNorm,
    "MoERunner": AscendMoERunner,
    ...   # 共 30 多项
}
for name, op_cls in REGISTERED_ASCEND_OPS.items():
    registered_cls = CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)
```

```python title="vllm_ascend/ops/activation.py：AscendSiluAndMul"
class AscendSiluAndMul(SiluAndMul):
    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        out = torch_npu.npu_swiglu(x)
        return out
```

这正是第五章第 3 节的两种介入方式合在一起：`register_oot` 让模型里的 `SiluAndMul()` 构造出 `AscendSiluAndMul`，`dispatch_forward()` 看到平台是 OOT，绑定 `forward_oot`。310P 等型号还会用另一组类覆盖表中的几项。

适配时不能只追求“能运行”，还需要确认：

- 算子是否支持目标数据类型；
- 输入输出布局是否一致；
- 是否产生隐式数据类型转换；
- 是否存在 CPU 回退；
- 是否引入不必要的设备同步；
- 是否支持动态 shape；
- 是否适合 decode 阶段的小 batch 场景。

例如，一个算子即使功能正确，但每次执行都触发设备同步，也可能严重拖慢 token 生成速度。因此，算子适配需要同时验证五件事：

1. 数值正确；
2. 形状正确；
3. 设备放置正确；
4. 异步执行正确；
5. 性能可接受。

### 6. 量化支持

量化是硬件适配中非常容易产生差异的部分。同一种量化名称，在不同硬件平台上可能对应不同实现：

- 权重存储格式
- 激活量化格式
- 缩放因子布局
- 反量化位置
- 矩阵乘法 kernel
- KV Cache 数据类型

因此，平台需要明确支持哪些量化方式，以及每一种量化方式对应什么实现。vLLM 用一个类属性加一个检查方法：

```python title="vllm/platforms/interface.py：Platform.verify_quantization"
supported_quantization: list[str] = []

@classmethod
def verify_quantization(cls, quant: str) -> None:
    """Verify whether the quantization is supported by the current platform."""
    if cls.supported_quantization and quant not in cls.supported_quantization:
        raise ValueError(
            f"{quant} quantization is currently not supported in {cls.device_name}."
        )
```

`ModelConfig` 解析出模型的量化方法后调用它。昇腾的列表有 6 项：`ascend`（昇腾自己的 ModelSlim 格式）、`compressed-tensors`、`fp8`、`deepseek_v4_fp8`、`modelopt_mxfp8`、`mxfp8`；每一项由插件用 `register_quantization_config` 注册一个昇腾版的配置类。流程是：

1. 模型要求某种量化格式
2. 平台能力检查：`verify_quantization()`
3. 支持 → 选择对应的量化方法和 kernel
4. 不支持 → 启动时报错

这也是硬件抽象的重要价值：

> **把硬件限制变成可查询、可验证的能力，而不是隐藏在深层 kernel 错误中。**

### 7. 分布式通信与并行策略

单卡推理只是硬件适配的一部分。大模型部署经常需要：

- Tensor Parallel；
- Pipeline Parallel；
- Data Parallel；
- Expert Parallel；
- 多进程多卡执行；
- 节点间通信。

在 NVIDIA 环境中，常见通信组件是 NCCL；在昇腾环境中，则需要对接 HCCL。昇腾插件需要处理：

- 通信后端初始化：`NPUWorker` 调 `init_distributed_environment(..., "hccl")`；
- rank 和 world size；
- NPU 卡号与进程绑定；
- 集合通信算子；
- 通信拓扑；
- 多机环境变量；
- 通信异常和超时；
- Tensor Parallel 所需的 AllReduce、AllGather、ReduceScatter 等操作。

逻辑上，Serving 核心只需要表达：

```python title="Serving 核心只表达 all_reduce"
communicator.all_reduce(tensor)
```

而具体实现由平台提供：

- CudaPlatform → CudaCommunicator → NCCL
- NPUPlatform → NPUCommunicator → HCCL

`NPUCommunicator` 继承 `DeviceCommunicatorBase`，大部分操作沿用基类经 `torch.distributed` 调 HCCL，自己只重写一部分，例如 all-reduce 支持量化通信，MoE 的 all-to-all 由 `_NpuAll2AllManager` 管理。

如果通信层没有正确适配，模型可能单卡正常、多卡却出现：

- 初始化失败；
- rank 卡死；
- 输出不一致；
- 通信性能异常；
- 进程无法正常退出。

所以，硬件适配的验证范围必须覆盖单卡和多卡。

## 八、插件的边界：给主仓库打的补丁

“Out-of-Tree”经常被简化成一句话：

> 安装插件就可以支持新硬件，主仓库一行代码都不用改。

这句话表达了 OOT 的目标，但从工程角度看需要更谨慎。OOT 能否做到真正独立，取决于主仓库是否已经提供足够稳定的扩展点，包括：

- Platform 接口；
- 平台注册机制；
- Attention Backend 接口；
- Worker 基类；
- Device Communicator 接口；
- kernel 导入约定；
- 配置检查入口；
- 模型执行接口；
- KV Cache 和内存管理边界。

如果某项能力还没有抽象出来，插件就可能需要：

- 提交主仓库补丁；
- 扩展新的注册点；
- 临时使用兼容层；
- 等待上游版本提供接口；
- 针对不同 vLLM 版本维护不同分支。

vllm-ascend 用的是第三种：在运行时把主仓库里的类或函数换成自己的版本。

### 1. 补丁打在哪里

补丁都放在 `vllm_ascend/patch/` 下，分两组，打的时机不同：

| 组 | 文件数 | 什么时候打 | 由谁触发 |
|---|---:|---|---|
| `patch/platform/` | 25 | Worker 启动之前，影响调度器、EngineCore、配置 | `NPUPlatform.pre_register_and_update()` 和 `vllm.general_plugins` 的几个入口，调用 `adapt_patch(is_global_patch=True)` |
| `patch/worker/` | 27 | 每个 Worker 进程初始化时 | `NPUWorker.__init__` 调用 `adapt_patch()` |

Table: vllm-ascend v0.35.0rc1 的两组补丁

`patch/__init__.py` 给每个补丁写了四项：替换了什么（Target）、为什么（Why）、怎么做（How）、什么时候删（Future Plan），还附上对应的上游 PR。按「为什么」归类，几个有代表性的：

| 替换的主仓库对象 | 为什么要打 | 什么时候能删 |
|---|---|---|
| `Scheduler`、`DPEngineCoreProc` | 昇腾要用自己的均衡调度和 DP 负载均衡；DP 的 EngineCore 没有给平台留选择接口 | 主仓库合入对应 PR，或提供调度与 EngineCore 的插件接口 |
| `FusedMoEFactory` | DeepSeek 等模型直接调用这个工厂函数，要在模型导入前换成 `AscendMoERunner` | 主仓库提供选择 MoE runner 的接口 |
| 投机解码的 CUDA Graph 管理器（Eagle / MTP、DFlash） | 主仓库在这里直接用 CUDA Graph，昇腾要换成 ACL graph | 主仓库让图管理器也能按平台选 |
| `BlockTables`、`InputBatch` | 槽位索引要 int32（第七章第 4 节）；构造 dummy 输入的方式和 vLLM 不同 | 昇腾侧能用 int64、行为与 vLLM 对齐之后 |

Table: vllm-ascend 补丁举例：替换了什么、为什么、什么时候能删

除了补丁文件，还有一种更隐蔽的办法。`NPUModelRunner` 继承 `GPUModelRunner`，而后者内部直接写了 `torch.cuda.Stream`、`torch.cuda.graph` 等（第一章第 3 节的前提 ①）。插件在构造父类时套一层上下文：

```python title="vllm_ascend/worker/v2/utils.py：torch_cuda_wrapper（节选）"
@contextmanager
def torch_cuda_wrapper():
    torch.cuda.Event = torch.npu.Event
    torch.cuda.Stream = torch.npu.Stream
    torch.cuda.current_stream = torch.npu.current_stream
    torch.cuda.CUDAGraph = UpdatableGraph
    torch.cuda.graph = torch_npu_graph_wrapper
    torch.cuda.synchronize = torch.npu.synchronize
    torch.cuda.mem_get_info = torch.npu.mem_get_info
    ...
    yield
```

```python title="vllm_ascend/worker/v2/model_runner.py：NPUModelRunner.__init__（节选）"
with torch_cuda_wrapper():
    super().__init__(vllm_config, device)
```

`platform.py` 开头还有一行 `os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"`，注释是 `todo: please remove it when solve cuda hard code in vllm`。这几处都说明同一件事：前提 ① 还没有完全收进 `Platform`，主仓库的 GPU 代码里写死的 CUDA 调用，插件只能在外面替换。

### 2. 补丁会随接口出现而消失

补丁不是终点。`NPUPlatform.register_triton_kernel_overrides()` 的注释写着，它经由主仓库新增的官方钩子替换 Triton kernel，取代了之前的 `patch/worker/patch_triton.py`。主仓库每加一个钩子，插件就能删掉一个补丁；反过来，插件的补丁清单就是主仓库还缺哪些扩展点的清单。

因此，更准确的表述是：

> **OOT 把硬件实现从主仓库中隔离出来，但它仍然依赖主仓库提供稳定的扩展契约。**

这也是为什么平台适配不只是“写一个 `NPUPlatform` 类”。它还需要持续跟踪：

- vLLM 内部接口变化；
- attention metadata 变化；
- Worker 生命周期变化；
- KV Cache 布局变化；
- 分布式接口变化；
- PyTorch 和 CANN 版本兼容性；
- 不同硬件型号的能力差异。

vllm-ascend 的做法是跟着 vLLM 的版本发布：每个 vLLM 版本对应一个 vllm-ascend 版本（v0.35.0rc1 对应 vLLM v0.35.0），版本表里同时写明要求的 CANN、torch、torch_npu 版本。一个成熟的 OOT 插件，实际上是一个独立的适配层和发行生态。

## 九、验收：五条检查

### 1. 检查一：Serving 核心是否出现设备判断？

在 vLLM v0.35.0 里搜 `is_cuda()`、`is_rocm()`、`is_xpu()`、`is_cpu()`、`is_tpu()`、`is_cuda_alike()`、`is_out_of_tree()` 和 `device_type ==`，不算 `vllm/platforms/` 本身：

| 目录 | 匹配行数 | 说明 |
|---|---:|---|
| `v1/core/`（Scheduler、KVCacheManager） | 2 | `AsyncScheduler` 里 XPU 可以关掉 PP 的 decode 微批 |
| `v1/engine/`（EngineCore、进程管理） | 5 | 启动进程时的环境设置 |
| `v1/executor/` | 5 | Ray 和多进程启动时的设备环境变量 |
| `v1/worker/`、`v1/attention/`、`v1/sample/` | 142 | Worker 层，本来就与设备有关 |
| `model_executor/`、`models/` | 659 | 算子和模型的平台实现 |
| `distributed/`、`config/`、`compilation/` 及其他 | 234 | 通信、配置默认值、编译 |
| 合计 | 1047 | |

Table: vLLM v0.35.0 平台判断的分布（不含 vllm/platforms/）

**说明**：

- **Serving 核心几乎干净**：Scheduler 和 KVCacheManager 所在的 `v1/core/` 只有 2 行，都在 `AsyncScheduler.__init__` 里，而且是一个开关的默认值，不是两套逻辑。
- **六成多落在算子和模型里**：这一层本来就按平台实现，第五章的 `CustomOp`、模型目录都在这里。
- 这些判断如果大量出现在 Scheduler、请求状态机和 KV Cache 逻辑中，说明硬件边界已经被突破。

### 2. 检查二：平台能力是否可以被查询？

例如：

```python title="平台能力的查询入口"
current_platform.get_attn_backend_cls(...)
current_platform.get_device_communicator_cls()
current_platform.import_kernels()
current_platform.check_and_update_config(...)
current_platform.verify_quantization(...)
current_platform.supports_fp8()
```

如果上层必须自己判断“这个芯片是否支持某算子”，说明能力抽象还不够完整。检查一里那 1047 行，很多就是还没有对应能力方法的地方。

### 3. 检查三：不支持的配置是否能提前失败？

> [!NOTE] Java 经验参照：fail-fast 只能盖住一半
>
> 「不支持的组合在启动时就报错，而不是跑到一半才炸」是熟悉的 fail-fast：构造时校验完参数，之后的调用就不用再防。这里只能做到一半，因为**这一类系统里的「不支持」有两种**。一种是真的不支持：某个 attention 后端在这块芯片上没有实现，启动时查一下能力就能挡住，这正是本节要求的那种检查。另一种是支持但很慢：算子有一份通用实现能跑出正确结果，只是比特化实现慢一个量级；这种情况下没有任何异常可抛，启动检查也不该拦它（拦了就没法先跑通再优化）。所以这套机制的验收必须分成两条：本章前四条查「能不能挡住真的不支持」，最后一条查「跑起来之后是不是只是能跑」。后一条没有自动化办法，只能跑基准。

理想情况是：

1. 启动阶段发现不支持
2. 给出明确错误信息

而不是：

1. 服务启动成功
2. 请求执行到某个深层 kernel 时崩溃

v0.35.0 和 vllm-ascend 里的例子：

- **量化方法**：`verify_quantization()` 在构造配置时抛 `ValueError`（第七章第 6 节）。
- **attention**：CUDA 平台没有合法的后端时，把每个候选被拒的原因一起报出来；昇腾在选定后端后再检查 `kv_cache_dtype`。
- **GPU 专用选项**：`NPUPlatform.check_and_update_config()` 里的 `_fix_incompatible_config()` 把 `disable_cascade_attn`、`cpu_kvcache_space_bytes` 等 GPU 专用参数重置为安全值，并打一条 warning。这是另一种处理：不报错，改掉，但让用户看见。

### 4. 检查四：插件是否能独立演进？

一个好的 OOT 适配应该能够：

- 独立发布；
- 独立测试；
- 独立适配硬件驱动和算子库版本；
- 尽量减少对主仓库的侵入；
- 在主仓库升级时有清晰的兼容边界。

最后一条的现状：vLLM 的插件文档只保证写进文档的接口（例如 `ModelRegistry.register_model`）一直可用，和所用 vLLM 版本的兼容由插件作者负责。所以 vllm-ascend 按 vLLM 的每个版本发一个配套版本；第八章的 52 个补丁文件，就是「尽量减少侵入」还没做到的部分。

### 5. 检查五：是否只完成了“能跑”，还是同时完成了“跑得好”？

硬件适配至少要验证：

- 功能正确
- 数值正确
- 数据类型正确
- KV Cache 正确
- 多卡通信正确
- 性能达到预期
- 异常处理可用

能在 NPU 上返回结果，只能说明适配链路打通了；能在真实模型、真实 batch 和真实上下文长度下稳定达到目标吞吐，才算完成了工程适配。

## 十、本文小结：Platform 是边界，不是万能胶

这一篇最重要的结论可以概括为三句话。

第一：

> **Serving 核心应该依赖抽象能力，而不是依赖具体芯片。**

一次请求经过的模块里，Engine、Scheduler、KV Cache Manager 都不关心设备；v0.35.0 的 `v1/core/` 只剩 2 行平台判断。

第二：

> **Platform 是硬件能力中心，但不是所有底层组件的唯一调用父类。**

Worker、Device Communicator、Attention Backend、CustomOp 的实现、模型的平台目录，都从 Platform 获取能力或由 Platform 指定类名；它们各有自己的接口和实现树，是几条并行的路径。

第三：

> **Out-of-Tree 让硬件适配可以独立演进，但前提是主仓库提供稳定的扩展契约。**

插件用 entry point 登记，探测时插件优先；契约没覆盖到的地方，插件只能在运行时打补丁，补丁清单就是主仓库还缺的扩展点。

因此，vLLM 的硬件解耦并不是简单地增加几个平台类，而是建立了多层边界：Serving Core / 抽象契约 / 平台实现 / 硬件运行时 / kernel。最终，硬件差异应该停留在最底层：

1. 芯片差异
2. 运行时差异
3. 平台实现差异
4. Backend / Worker / kernel 差异
5. Serving 核心保持稳定

这正是一个高性能推理框架面对异构硬件时最重要的架构能力：

> **让底层硬件快速变化，让上层 Serving 逻辑尽量不变。**

## 十一、自测

1. `Platform` 的方法大致分哪几类？每类举两个方法。

   <details markdown="1"><summary>答案</summary>

   三类。返回类名：`get_attn_backend_cls()`、`get_device_communicator_cls()`（还有 `get_punica_wrapper()`、`get_static_graph_wrapper_cls()`）；检查和改写配置：`check_and_update_config()`、`verify_quantization()`（还有 `pre_register_and_update()`）；回答能力：`supports_fp8()`、`get_device_total_memory()`、`supported_dtypes`。没有 `get_worker_cls()`，Worker 类在 `check_and_update_config()` 里通过 `worker_cls` 指定。

   </details>

2. 一台 NVIDIA 服务器上装了 vllm-ascend，没有设 `VLLM_PLUGINS`，`current_platform` 是什么？如果再装一个平台插件，它也返回了类名，会怎样？

   <details markdown="1"><summary>答案</summary>

   是 `NPUPlatform`：内置的 `cuda` 和插件 `ascend` 都命中，插件优先；vllm-ascend 的 `register()` 不检查设备，总返回类名。之后 Worker 初始化 NPU 设备时失败。再装一个也命中的平台插件，两个插件同时命中，`resolve_current_platform_cls_qualname()` 抛 `RuntimeError`。

   </details>

3. Attention Backend 为什么不是 Platform 的子类，而是由 Platform“派发”？

   <details markdown="1"><summary>答案</summary>

   一个平台可以有多个 backend（CUDA 上 FlashAttention / FlashInfer / Triton / FlexAttention，MLA 另有一组），backend 的接口（元数据构建、prefill / decode 的 forward、支持的 head size 与 dtype）与平台无关；Platform 只负责按条件选一个类名，实现树独立。否则每个 backend 都要继承平台，组合爆炸。

   </details>

4. 一个新硬件厂商想让 vLLM 跑在自己的芯片上，最少要提供什么？要改 vLLM 主仓库吗？

   <details markdown="1"><summary>答案</summary>

   一个 `Platform` 子类（`_enum = PlatformEnum.OOT`、`device_type`、`check_and_update_config()` 里填 `worker_cls`、`get_attn_backend_cls()`、`get_device_communicator_cls()`），一个 Worker，至少一个 Attention Backend，一个 Device Communicator；其余算子可以先退回 `forward_native`。用 `vllm.platform_plugins` entry point 登记，注册函数返回平台类的全名。主仓库已有的扩展点够用时不用改；不够用时要么给主仓库提 PR 加钩子，要么像 vllm-ascend 那样在运行时打补丁。

   </details>

5. 用第七章第 4 节的例子：`block_size = 4`，请求的 `block_ids = [5, 2]`，第 6 个 token（从 0 数）在哪个槽位？换到昇腾上，哪些东西变了？

   <details markdown="1"><summary>答案</summary>

   `block_ids[6 // 4] × 4 + 6 % 4 = 2 × 4 + 2 = 10`。换到昇腾上，块号和槽位都不变；变的是 KV 张量所在的设备、槽位索引的整数类型（int32，vLLM 默认 int64，靠补丁替换 `BlockTables`）、读写它的 attention kernel。实际部署中昇腾不指定块大小时用 128。

   </details>

6. “Out-of-Tree 的前提是主仓库提供稳定的扩展契约”：契约不够时会发生什么？vLLM 和插件各怎么缓解？

   <details markdown="1"><summary>答案</summary>

   插件只能在运行时替换主仓库的类或函数（vllm-ascend v0.35.0rc1 有 52 个补丁文件），主仓库每次改内部实现，补丁都可能失效，插件被迫跟着每个版本发布。vLLM 的缓解：把差异收进 `Platform` 的新钩子（如 `register_triton_kernel_overrides()`、`get_moe_backends()`、`get_kv_cache_config_builder_cls()`），文档化的插件接口保证可用；插件的缓解：每个补丁写明原因和删除条件，钩子出现后删掉对应补丁，并按 vLLM 版本发配套版本。

   </details>

[^q0]: 让芯片差异停在最底层，靠多层边界：Serving Core（Scheduler、KVCacheManager、请求生命周期）只依赖抽象能力；抽象契约（`Platform` 接口、Attention Backend 接口、Device Communicator 接口、Worker 接口）定义能力而不定义实现；平台实现（CUDA / ROCm / TPU / XPU / CPU / 树外插件）各自满足契约。三句话：**Serving 核心依赖抽象能力而不依赖具体芯片**，一次请求经过的 Engine、Scheduler、KV Cache Manager 都不关心设备，碰到芯片的只有设备、kernel、通信三处（[第一章](#一总览换一块芯片哪些模块要换)、[第二章](#二原则serving-核心不认芯片)）；**Platform 是硬件能力中心但不是所有底层组件的唯一父类**，每个进程第一次访问时探测内置平台和插件、插件优先，之后 Worker、通信、Attention Backend、CustomOp、模型目录各自从它取类名或能力（[第三章](#三platform-的解析启动时认出当前平台)到[第五章](#五kernel-的平台分派attention-backendcustomop-与模型目录)）；**Out-of-Tree 让硬件适配独立演进**，插件经 `vllm.platform_plugins` 注册，前提是主仓库提供稳定的扩展契约，契约没覆盖的地方插件只能打补丁（[第六章](#六硬件插件实现放在主仓库之外)到[第八章](#八插件的边界给主仓库打的补丁)）。验收看 `is_cuda()` 这类判断落在哪：v0.35.0 的 `v1/core/` 只有 2 行，六成多在算子和模型里（[第九章](#九验收五条检查)）。
