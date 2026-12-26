---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（16）：硬件解耦：如何不让芯片差异污染 Serving 核心？
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。


前面几篇讨论了三种变化来源：输入在变——同一个 batch 里的请求各带 LoRA、各带图片时，引擎如何把破掉的假设缝回去（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）；输出在变——采样参数与结构化输出如何按请求改写「从 logits 到 token」这一步（[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)）；模型在变——面对不断变化的模型结构，Serving 框架如何通过统一接口、模型注册和模块化执行路径，降低新模型接入成本（[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)）。

但输入、输出和模型都还只是软件侧的变化。

在真实部署环境中，硬件同样在快速变化。GPU 不再是唯一选择，AMD ROCm、华为昇腾 Ascend、Intel XPU、Google TPU 以及各种专用加速器，都在参与大模型推理基础设施的竞争。

这就带来一个更棘手的问题：

> **如何让同一套 Serving 逻辑运行在不同芯片上，同时避免芯片差异渗透到 Scheduler、KV Cache 和请求生命周期管理之中？[^q0]**

vLLM 的答案不是在核心代码里堆积更多硬件分支，而是建立一套平台抽象、后端选择和插件扩展机制，把硬件差异尽可能隔离在系统边界之外。

## 一、总览：平台抽象、后端选择与插件扩展

### 1. 本篇的主线：换一块芯片，要换的东西落在哪里

全篇跟着一个动作走：把一块新芯片接进来。它在启动时先要被认出来，之后 Serving 核心对它的全部提问都经过同一个入口，入口下面分成几条各自独立的实现路径；这些实现放在主仓库之外，但有一部分东西放不出去；最后把各部分串成一次请求的执行路径，再用五条检查验收。本篇按这条线组织：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一块新芯片从被认出来到验收
flowchart TB
    C2["<b>原则：核心代码里不出现芯片名（第二章）</b><br/>• Scheduler、KV Cache、请求生命周期不许做设备判断<br/>• 判断只允许发生在一个地方"]
    subgraph ENTRY["Platform：统一入口（第三、四章）"]
        direction TB
        C3["<b>启动：先把平台认出来（第三章）</b><br/>• 按顺序探测，插件也参与候选<br/>• 认出来之后变成全局唯一的那个入口"]
        C4["<b>核心的全部提问都走这个入口（第四章）</b><br/>• attention 用哪个后端<br/>• 平台自己的 kernel 从哪导入<br/>• 通信组、配置检查、Worker 与设备<br/>• 这几条是并行的路径，不是一棵继承树"]
        C3 -- "认出来之后，核心怎样向它提问" --> C4
    end
    subgraph OOT["实现放到主仓库之外（第五到七章）"]
        direction TB
        C5["<b>Out-of-Tree 插件架构（第五章）</b><br/>• 插件依赖主仓库的接口与自家运行时<br/>• 硬件厂商可以独立发布适配版本"]
        C6["<b>昇腾适配要解决的七项（第六章）</b><br/>• 平台识别与注册、Worker 与设备生命周期<br/>• Attention Backend、KV Cache 与内存管理<br/>• 算子、量化、分布式通信"]
        C7["<b>但有一部分放不出去（第七章）</b><br/>• 接口本身要加方法时得改主仓库<br/>• 「主仓库完全不用改」是误解"]
        C5 -- "用昇腾逐项对照" --> C6
        C6 -- "哪些仍要回主仓库" --> C7
    end
    C8["<b>一次请求在异构硬件上的执行路径（第八章）</b><br/>• Engine、Scheduler、KV Cache Manager 不关心设备<br/>• Worker 管设备生命周期，Attention Backend 调平台 kernel"]
    C9["<b>验收：五条检查（第九章）</b><br/>• 核心里还剩几处设备判断<br/>• 能力能不能被查询、不支持的配置能不能提前失败<br/>• 插件能不能独立演进<br/>• 以及最后一条：是「能跑」还是「跑得好」"]
    C2 -- "判断收到哪里：先认出平台" --> C3
    C4 -- "这些路径的实现由谁提供" --> C5
    C7 -- "各部分拼起来" --> C8
    C8 -- "拼好之后怎样验收" --> C9
    classDef rule fill:#f5f5f5,stroke:#616161;
    classDef path fill:#e3f2fd,stroke:#1565c0;
    classDef plug fill:#eff9f4,stroke:#4b9477;
    classDef run fill:#f3e5f5,stroke:#7b1fa2;
    classDef check fill:#fff8e1,stroke:#f9a825;
    class C2 rule;
    class C3,C4 path;
    class C5,C6,C7 plug;
    class C8 run;
    class C9 check;
```

**说明**：

- **核心代码里不出现芯片名**（[第二章](#二一条设计原则硬件适配不能污染-serving-核心)）：这是全篇唯一的原则，后面所有机制都是为了让它成立。它也给出了一个可以数的判据，第九章第 1 节就按这个数来验收。
- **先把平台认出来**（[第三章](#三platform硬件能力的统一来源)）：识别发生在启动最早的阶段，而且每个进程各做一次——[第六章第 1 节](#1-平台识别与注册)的时序图是昇腾这条路的具体版本。
- **全部提问都走同一个入口**（[第四章](#四platformattention-backend-与-kernel-backend-的真实关系)）：这一章讲的是「几条并行路径」这个形状——attention 的选择、kernel 的导入、通信组的提供彼此独立，所以一块芯片可以只实现其中几条就先跑起来。[第四章第 4 节](#4-为什么-attention-要单独做-selector)解释为什么 attention 还要额外做一层选择。
- **Out-of-Tree 插件架构**（[第五章](#五out-of-tree-插件架构把新硬件放到主仓库之外)）：新硬件的实现放在主仓库之外；插件化的收益不是「不用改代码」，而是「改的代码不在别人的发布节奏里」。
- **昇腾适配要解决的七项**（[第六章](#六昇腾适配需要解决哪些问题)）：平台识别、Worker 与设备生命周期、Attention Backend、KV Cache、算子、量化、通信，逐项对照一块新芯片在插件里要实现什么。
- **但有一部分放不出去**（[第七章](#七oot-适配的边界不是主仓库完全不用改)）：凡是要给抽象加一个新方法、或者核心流程要多一个挂点的情况，都得回主仓库——这是边界的真实位置。
- **一次请求的执行路径**（[第八章](#八一次请求在异构硬件上的执行路径)）：把前面的模块按一次请求的时序串起来，设备相关的只剩 Worker、Attention Backend 和底下的设备。
- **五条检查**（[第九章](#九如何判断硬件适配是否真正做到了解耦)）：前四条查解耦，最后一条查性能。两类问题的处理方式完全不同：解耦问题能靠重构解决，性能问题只能靠特化 kernel（[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)里第三层的那件事）。

### 2. 硬件抽象里的几个对象：谁创建、活在哪一侧、活多久、谁能看见

这一篇的对象少，但「活在哪个进程」和「什么时候定下」特别关键——绝大多数接入故障都是这两列对不上：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 平台对象（全局唯一的那个入口） | 启动最早阶段按顺序探测得到，插件参与候选 | **每个进程各一份**：主进程与各 Worker 都要解析一次 | 整个进程 | 核心代码只通过它提问，不直接认芯片 | 第三章 |
| 平台自己的算子库 | 解析平台时顺带导入，注册成框架的自定义算子 | 导入它的那个进程 | 整个进程 | 真正在设备上调用它的只有执行模型的进程 | 第四章第 2 节 |
| attention 后端的选择结果 | 启动时按平台、模型规格与 dtype 选定 | Worker 进程 | 整个实例 | 只有 attention 层 | 第四章第 1 节 |
| 通信组的平台实现 | 建立并行组时由平台提供 | 各 Worker 进程 | 整个实例 | 同一组内的 rank | 第四章第 3 节 |
| Worker 与设备对象 | 平台指定用哪个类，启动时实例化 | 各 Worker 进程 | 整个实例 | 执行器只按接口调用 | 第六章第 2 节 |
| 插件的注册入口 | 安装插件包时声明，启动时被发现 | 主进程发现，各进程各自加载 | 整个进程 | 平台探测阶段 | 第五章 |
| 「这个配置本平台不支持」的检查结论 | 启动时的配置检查 | 主进程 | 启动期间 | 用户——它决定是提前报错还是跑起来之后性能断崖 | 第九章第 3 节 |

Table: 硬件抽象里的对象及其生命周期

**说明**：

1. **平台对象是「每个进程各一份」而不是「全局一份」**——主进程解析它只为回答配置问题，真正在设备上干活的是 Worker 进程里的那一份，这条区分和[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)里「主进程不 import 模型类」是同一个考虑。
2. **这一列里没有任何对象是「一步」的寿命**，全部在启动时定下、整个实例不变——这正是硬件变化属于**部署级**变化、而不是请求级变化的原因。

### 3. 三道边界

本篇围绕上面这句话的三个组成部分展开。**平台抽象**：`Platform` / `current_platform` 是硬件能力的统一来源，Serving 核心只依赖抽象能力而不依赖具体芯片；**后端选择**：Platform、Attention Backend 与 Kernel Backend 之间是几条并行路径而不是一棵继承树，Attention 单独做 Selector 有其原因；**插件扩展**：Out-of-Tree 机制让新硬件放到主仓库之外独立演进。随后用昇腾适配作为案例，逐项看一块新芯片需要解决哪些问题、主仓库仍需改什么，一次请求在异构硬件上如何执行，最后给出五条检查项来判断硬件适配是否真正做到了解耦。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一条设计原则 | 硬件适配不能污染 Serving 核心：反例与原则 |
| 三 | Platform | 硬件能力的统一来源；`current_platform` 如何出现 |
| 四 | Platform、Attention Backend 与 Kernel Backend | 三条路径的真实关系；为什么 Attention 要单独做 Selector |
| 五 | Out-of-Tree 插件架构 | 把新硬件放到主仓库之外 |
| 六 | 昇腾适配需要解决哪些问题 | 平台识别、Worker 与设备生命周期、Attention Backend、KV Cache、算子、量化、通信 |
| 七 | OOT 适配的边界 | 不是“主仓库完全不用改” |
| 八 | 一次请求在异构硬件上的执行路径 |  |
| 九 | 如何判断硬件适配是否真正做到了解耦 | 五条检查项 |
| 十 | 本文小结 | Platform 是边界，不是万能胶 |
| 十一 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、一条设计原则：硬件适配不能污染 Serving 核心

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
%% 图：硬件适配的理想依赖关系：Serving Core 只依赖 Platform 抽象层，CUDA / ROCm / Ascend / XPU 在其下各自实现
graph TD
    CORE["<b>vLLM Serving Core</b><br/>只依赖抽象能力，不包含芯片分支<br/>• Scheduler<br/>• KV Cache Manager<br/>• EngineCore"]

    CORE --> PLATFORM

    PLATFORM["<b>Platform 抽象层</b><br/>• 设备能力<br/>• 数据类型<br/>• 通信<br/>• 算子导入<br/>• Attention Backend 选择"]

    PLATFORM --> CUDA
    PLATFORM --> ROCM
    PLATFORM --> ASCEND
    PLATFORM --> XPU

    CUDA["<b>CudaPlatform</b><br/>• CUDA / cuBLAS / FlashAttention<br/>• FlashInfer / Triton"]
    ROCM["<b>RocmPlatform</b><br/>ROCm / HIP / AITER"]
    ASCEND["<b>AscendPlatform（OOT）</b><br/>CANN / ACL / NPU Kernel"]
    XPU["<b>XPU Platform</b><br/>oneAPI / XPU Kernel"]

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
- 具体 Kernel 是哪个动态库？
- 通信实现是 NCCL、RCCL（ROCm Communication Collectives Library，AMD 上的 NCCL 移植版）还是 HCCL？

这些问题应该由平台层回答。

## 三、Platform：硬件能力的统一来源

在 vLLM 中，`Platform` 可以理解为硬件适配的“能力中心”。

它并不是简单的设备名称包装，而是向上层提供一组相对稳定的能力查询接口，例如：

- 设备类型和设备名称；
- 当前设备的计算能力；
- 支持的数据类型；
- 支持的量化格式；
- 默认通信后端；
- Attention Backend 选择；
- 底层扩展导入；
- Device Communicator；
- 平台级配置检查；
- 平台相关的 Worker 或执行组件。

从抽象上看，上层代码依赖的是这样的接口：

```python title="Platform 接口的抽象"
class Platform:
    device_name: str
    device_type: str

    @classmethod
    def get_attn_backend_cls(cls, ...):
        ...

    @classmethod
    def import_kernels(cls):
        ...

    @classmethod
    def get_device_communicator_cls(cls):
        ...

    @classmethod
    def get_punica_wrapper(cls):
        ...

    @classmethod
    def check_and_update_config(cls, config):
        ...
```

不同平台提供不同实现，但上层不需要知道这些实现的细节。

可以把它理解为：

1. 上层代码提出能力问题
2. Platform 提供平台事实
3. 具体 Backend 或 Kernel 被选择

这里的关键不是“所有硬件都实现完全相同的代码”，而是：

> **所有硬件都通过相对稳定的抽象边界向 Serving 核心提供能力。**

### 1. `current_platform` 是如何出现的？

> [!NOTE] Java 经验参照：服务发现，但解析本身有副作用
>
> 「按顺序探测几个候选、第一个认领的胜出、结果存成一个全局入口」，形状上就是 ServiceLoader 加一个单例持有者。两处差别需要留意。第一，**解析这件事本身有副作用**：认领成功往往意味着导入了该平台的运行时和算子库，于是「查一下当前是什么平台」这种看起来只读的调用，可能顺带把一堆东西装进当前进程——所以它在什么时机被第一次调用是有讲究的，不能像读一个配置项那样随手调。第二，**它不是进程间共享的单例**：主进程和每个 Worker 进程各解析一次，各自持有自己那一份；主进程那一份只用来回答配置问题，真正在设备上干活的是 Worker 里的那一份。把它当成「全局一个」来推理，就会在多进程启动顺序上得出错误结论。


程序启动时，vLLM 需要先确定当前运行平台。这个过程通常涉及：

1. 读取运行环境和设备配置；
2. 检测可用设备；
3. 加载内置平台或外部平台插件；
4. 选择与当前环境匹配的平台实现；
5. 将平台对象暴露为全局使用的 `current_platform`。

因此，后续代码不需要到处重新判断设备类型，而是统一读取：

```python title="统一读取 current_platform"
from vllm.platforms import current_platform
```

然后通过它获取设备能力。

实际初始化路径会随着 vLLM 版本、插件机制和部署方式变化，更准确的表述是：

> **`current_platform` 是运行时平台选择机制的统一出口。它背后可能来自内置平台，也可能来自通过插件机制注册的 Out-of-Tree 平台。**

## 四、Platform、Attention Backend 与 Kernel Backend 的真实关系

很多人第一次阅读 vLLM 硬件适配代码时，会自然地形成一种“三层调用栈”：

1. Platform Backend
2. Attention Backend
3. Kernel Backend

这种理解在 Attention 局部路径上有一定合理性，但如果把它当成整个硬件适配体系的真实结构，就会产生误解。

更准确的关系是：

> **Platform 是设备能力和运行时事实的来源；Attention Backend 是其中一个重要的动态选择器；大量其他 Kernel、通信组件和平台扩展则可以由 Platform 直接提供。**

整体关系更接近下面这样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 248}}}%%
%% 图：current_platform 的五条路径：Attention 选择、平台 kernel 导入、通信、配置检查、Worker / Device 执行
graph TD
    START["vLLM 启动"] --> DETECT["平台检测与注册"]
    DETECT --> CP["current_platform"]

    CP --> ATTENTION["Attention 选择路径"]
    CP --> KERNEL["平台 Kernel 路径"]
    CP --> COMM["通信路径"]
    CP --> CONFIG["平台配置检查"]
    CP --> WORKER["Worker / Device 执行路径"]

    ATTENTION --> SELECTOR["get_attn_backend()"]
    SELECTOR --> CONFIG2["AttentionSelectorConfig"]
    CONFIG2 --> PLATFORM_SELECT["current_platform.get_attn_backend_cls()"]
    PLATFORM_SELECT --> BACKEND["<b>Attention Backend</b><br/>• FlashAttention<br/>• FlashInfer<br/>• Triton<br/>• AITER<br/>• CANN Attention"]

    KERNEL --> IMPORT["import_kernels()"]
    IMPORT --> EXT["CUDA / HIP / CANN / XPU 扩展"]

    COMM --> COMM_IMPL["<b>通信实现</b><br/>• CudaCommunicator<br/>• RCCL、HCCL、XCCL 等"]

    CONFIG --> CHECK["dtype、quantization、并行配置检查"]
    WORKER --> DEVICE["设备初始化、内存管理、执行上下文"]
```

### 1. 路径一：Attention Backend 选择

Attention 是 vLLM 中最重要的动态后端选择场景之一。

典型入口可以抽象为：

```python title="get_attn_backend 的典型入口"
def get_attn_backend(
    head_size,
    dtype,
    kv_cache_dtype,
    use_mla,
    sliding_window,
    ...
):
    selector_config = AttentionSelectorConfig(
        head_size=head_size,
        dtype=dtype,
        kv_cache_dtype=kv_cache_dtype,
        use_mla=use_mla,
        sliding_window=sliding_window,
        ...
    )

    return current_platform.get_attn_backend_cls(
        selector_config
    )
```

平台在选择 Attention Backend 时，可能需要综合判断：

- 设备类型；
- GPU Compute Capability 或 NPU 能力；
- head size；
- query 和 KV 的数据类型；
- KV Cache 的数据类型；
- 是否使用 MLA；
- 是否启用 sliding window；
- 是否支持 prefix caching；
- 是否支持 paged attention；
- prefill 和 decode 的执行模式；
- 当前硬件是否存在对应 Kernel。

最终得到的可能是：

- FlashAttentionBackend
- FlashInferBackend
- TritonAttentionBackend
- AITER Attention Backend
- Ascend / CANN Attention Backend

可以用一个简化后的伪代码表示：

```python title="CudaPlatform.get_attn_backend_cls 的伪代码"
def _get_backend_priorities(use_mla, capability, use_non_causal, ...):
    if use_mla:
        ...  # MLA 另有一张表，按 capability 10.x / 12.x / 其他分
    if capability.major == 10 and not use_non_causal:  # B200 / GB200 等，causal
        return [FLASHINFER, FLASH_ATTN, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT]
    return [FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT]  # 含 H100

class CudaPlatform(Platform):

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, config):
        capability = cls.get_device_capability()

        if selected_backend is not None:  # --attention-backend 指定了：只校验它
            reasons = selected_backend.validate_configuration(capability, config)
            if reasons:
                raise ValueError(reasons)
            return selected_backend

        valid, invalid_reasons = [], {}
        for priority, backend in enumerate(_get_backend_priorities(...)):
            reasons = backend.validate_configuration(capability, config)
            if reasons:  # head size、dtype、kv_cache_dtype、block size 等不支持
                invalid_reasons[backend] = (priority, reasons)
            else:
                valid.append((priority, backend))

        if not valid:
            raise ValueError(f"No valid attention backend ... Reasons: {invalid_reasons}")
        return min(valid)[1]  # 校验通过的里面，优先级最高的
```

H100 上的默认顺序是 FlashAttention 第一、FlashInfer 第二，只有 compute capability 10.x 上的 causal attention 才把 FlashInfer 排在最前。排在前面的后端校验不过（比如 `kv_cache_dtype=fp8_e5m2`，FlashAttention 只接受 `fp8` / `fp8_e4m3`），就轮到下一个；被拒的原因都记在 `invalid_reasons` 里，全部不合法时报错信息逐个列出，用户设了 `--block-size` 而挤掉了更高优先级的后端时也据此打一条 warning。

这并不意味着所有平台都必须把选择逻辑写成同样的形式。平台可以根据自己的能力返回合适的实现。

### 2. 路径二：直接导入平台 Kernel

并不是所有底层算子都需要经过 Attention Backend。

平台可能直接加载自己的 C++、CUDA、HIP 或 CANN 扩展：

```python title="CudaPlatform.import_kernels"
class CudaPlatform(Platform):

    @classmethod
    def import_kernels(cls) -> None:
        import vllm._C_stable_libtorch
        import vllm._moe_C_stable_libtorch

        with contextlib.suppress(ImportError):
            import vllm._qutlass_C
```

这些扩展可能包含：

- MoE 相关算子；
- Quantization 相关算子；
- RMSNorm、RoPE 等基础算子；
- GEMM 或矩阵乘法优化；
- 自定义通信算子；
- 平台专用的运行时扩展。

它们的加载不需要经过 Attention Backend。

`import_kernels()` 只解决“把 `torch.ops._C.*` 这些符号装进进程”，还没有回答另一个问题：模型层里的一次 `SiluAndMul()(x)`，到底怎么走到不同后端的实现？这一步由 `vllm/model_executor/custom_op.py` 里的 `CustomOp` 基类负责。它的分派不是每次 forward 时做 `if is_cuda()`，而是在构造时一次性完成两层决策：先看插件有没有用 `CustomOp.register_oot` 把整个算子类换掉；再由 `dispatch_forward()` 根据“该算子是否启用”和 `current_platform` 选定一个 `forward_*` 方法，绑定到 `self._forward_method`，之后 `forward()` 只是转调它：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
%% 图：CustomOp 的分派：构造时先查插件整类替换，再按是否启用与 current_platform 一次性绑定 forward 实现
flowchart TB
    NEW["<b>算子构造</b><br/>• 模型层构造算子实例，如 SiluAndMul()<br/>• CustomOp.__new__ 查 op_registry_oot"]
    OOTCLS["<b>整类替换</b><br/>改为实例化插件用 register_oot 注册的替代类"]
    INIT["<b>__init__ → dispatch_forward()</b><br/>一次性绑定 self._forward_method"]
    ENABLED{"该算子是否启用？<br/>compilation_config.custom_ops"}
    NATIVE["<b>forward_native</b><br/>纯 PyTorch 实现，可被 torch.compile 融合"]
    PLAT{"current_platform 是哪一种？"}
    HIP["<b>is_rocm → forward_hip</b><br/>未重写时默认转调 forward_cuda"]
    OTHERS["<b>is_cpu / is_tpu / is_xpu / is_out_of_tree</b><br/>• → forward_cpu / _tpu / _xpu / _oot<br/>• 未重写时默认转调 forward_native"]
    CUDA["<b>其余 → forward_cuda</b><br/>• 调用 torch.ops._C.silu_and_mul<br/>• _C 扩展由 import_kernels() 加载"]

    NEW -->|"未注册"| INIT
    NEW -->|"已注册"| OOTCLS
    OOTCLS --> INIT
    INIT --> ENABLED
    ENABLED -->|"否"| NATIVE
    ENABLED -->|"是"| PLAT
    PLAT --> HIP
    PLAT --> OTHERS
    PLAT --> CUDA
    HIP -.->|"默认"| CUDA
    OTHERS -.->|"默认"| NATIVE

    classDef core fill:#e8f3ff,stroke:#4a90e2;
    classDef plugin fill:#fff4d6,stroke:#d99a00;
    classDef kern fill:#e8f8ee,stroke:#4a9c68;
    class NEW,INIT,ENABLED,PLAT core;
    class OOTCLS plugin;
    class CUDA,HIP kern;
```

**说明**：

第一，`forward_hip` 默认直接转调 `forward_cuda`，因为 vLLM 假设 HIP 编译出的 `_C` 扩展与 CUDA 版本接口相同；而 `forward_cpu` / `forward_tpu` / `forward_xpu` / `forward_oot` 默认都退回 `forward_native`，也就是“没有专用 Kernel 就用纯 PyTorch 跑”。各后端只需要重写自己有专用实现的那一个方法：以 `SiluAndMul` 为例，`forward_xpu` 被重写为转调 `forward_cuda`（XPU 也编译了 `_C`），`forward_cpu` 只在 PowerPC 上走 `_C`、其余架构走 native。

第二，“是否启用”这个分支由编译配置控制：算子被禁用时统一走 `forward_native`，让 `torch.compile` 有机会把它和相邻算子融合，这是 Kernel 路径与编译路径的交界。

第三，OOT 平台有两种介入方式——粗粒度的 `register_oot` 整类替换，或者细粒度地只实现 `forward_oot`——这两个钩子都在主仓库里，插件不必 patch `dispatch_forward()`。

### 3. 路径三：平台直接提供通信和其他组件

集合通信同样可能由平台直接决定：

```python title="CudaPlatform.get_device_communicator_cls"
class CudaPlatform(Platform):

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return (
            "vllm.distributed.device_communicators."
            "cuda_communicator.CudaCommunicator"
        )
```

不同硬件平台可能分别对接：

- NVIDIA GPU：→ NCCL
- AMD GPU：→ RCCL
- 昇腾 NPU：→ HCCL
- Intel XPU：→ XCCL 或对应通信实现

LoRA、量化、内存管理以及平台特有的执行组件，也可能走类似的直接派发路径。

因此，系统级的真实关系不是一条单链 `Platform → Attention Backend → 所有 Kernel`，而是 `current_platform` 的多路派发：

![current_platform 的多路派发](/img/in-post/hardware-abstraction-platform-dispatch.svg)

把这几条路径落到 v0.27.1 的内置后端和 OOT 插件上，每个扩展点分别由谁实现，可以对照下表（Worker 类名来自各平台 `check_and_update_config()` 对 `parallel_config.worker_cls == "auto"` 的填充，Attention 一列只列该平台 `get_attn_backend_cls()` 最常返回的几种）：

| 后端 | Platform 类 | Worker / ModelRunner | Attention Backend | `import_kernels()` 加载 | Device Communicator |
|---|---|---|---|---|---|
| CUDA | `CudaPlatform`（`cuda.py`，按 <span class="inline-tip" data-tip="NVIDIA Management Library：查询 GPU 状态与拓扑的管理库">NVML</span> 可用性选 `NvmlCudaPlatform` / `NonNvmlCudaPlatform`） | `gpu_worker.Worker` + `GPUModelRunner` | FlashAttention / FlashInfer / Triton 等，按 compute capability 与配置排优先级 | `_C_stable_libtorch`、`_moe_C_stable_libtorch`、可选 `_qutlass_C` | `CudaCommunicator`（NCCL） |
| ROCm | `RocmPlatform`（`rocm.py`） | 复用 `gpu_worker.Worker` + `GPUModelRunner` | `ROCM_AITER_FA` / `ROCM_ATTN` / `TRITON_ATTN` 等 | 继承 CUDA 列表，再加 `_rocm_C` | 复用 `CudaCommunicator`（底层为 RCCL） |
| CPU | `CpuPlatform`（`cpu.py`；`ZenCpuPlatform` 子类） | `CPUWorker` + `CPUModelRunner` | 固定 `CPU_ATTN`（`CPUAttentionBackend`） | `_C`（按 AVX2 / AVX512 选库） | `CpuCommunicator` |
| XPU | `XPUPlatform`（`xpu.py`） | `XPUWorker` + `XPUModelRunner` | `FLASH_ATTN` / `TRITON_ATTN` 等 | 只导入 `_moe_C`，不导入 `_C` | `XpuCommunicator`（XCCL） |
| TPU | `TpuPlatform`，由独立包 `tpu_inference` 提供，主仓库 `tpu.py` 只做转发 import | 由 `tpu_inference` 提供 | 由 `tpu_inference` 提供 | 无 `_C` 扩展 | 由 `tpu_inference` 提供 |
| OOT 插件（如 vllm-ascend） | 通过 `vllm.platform_plugins` entry point 注册的 `AscendPlatform` | 插件自带 NPU Worker / ModelRunner | 插件自定义 Backend（可经 `AttentionBackendEnum.CUSTOM` 注册） | 插件自己的 custom ops，或 `register_oot` 整类替换 | 插件提供（HCCL） |

Table: 内置后端与 OOT 插件在各扩展点的实现

**说明**：

- ROCm 与 CUDA 共用 Worker、ModelRunner 和 Communicator，差异只落在 Platform 与 Kernel 扩展两层——这是“上层稳定、底层替换”做得最彻底的一对。
- TPU 在 v0.27.1 里实际上已经走了和 OOT 插件相同的路径：主仓库只保留一个转发用的 `tpu.py`，真正实现在 `tpu_inference` 包里，这也说明第五章要讲的 Out-of-Tree 机制并不只是给第三方厂商用的。

### 4. 为什么 Attention 要单独做 Selector？

Attention 之所以被单独抽象出来，不只是因为它名字特殊，而是因为它同时具备三个特点：

1. **计算量大**：Attention 是推理性能的关键组成部分；
2. **硬件敏感**：不同设备对矩阵乘法、稀疏访问、KV Cache 读取的优化方式不同；
3. **场景复杂**：prefill、decode、paged KV Cache、MLA、不同 head size 和不同数据类型，都可能影响最优实现。

因此，Attention 往往需要根据运行配置动态选择后端。

例如，同一块 H100 上：

- **BF16、常见 head size**：FlashAttention
- **KV Cache 用 `fp8_e5m2`**：FlashAttention 校验不过，换成 FlashInfer
- **特殊模型结构或前两者都不满足**：Triton 或通用实现

而 RMSNorm、RoPE 等算子，很多时候可以通过平台扩展直接绑定。它们也可能存在多个实现，但通常不需要像 Attention 一样根据大量运行时条件进行复杂选择。

所以，Attention Selector 可以看作：

> **性能关键路径上的动态决策机制。**

而 `import_kernels()` 更像是：

> **平台级实现的加载和绑定机制。**

两者都属于硬件适配，但解决的问题不同。

## 五、Out-of-Tree 插件架构：把新硬件放到主仓库之外

如果每接入一种硬件，都必须修改 vLLM 主仓库，那么硬件生态很容易受到两个问题限制：

- 主仓库需要长期维护大量平台代码；
- 硬件厂商无法独立发布适配版本。

因此，vLLM 支持 Out-of-Tree，也就是 OOT 适配。

OOT 的核心思想是：

> **主仓库提供稳定的扩展接口，第三方通过独立包实现具体平台。**

以昇腾为例，适配包可以独立维护在 `vllm-ascend` 中，而不是把所有 CANN 相关代码直接放入 vLLM 主仓库。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：Out-of-Tree 插件架构：vllm-ascend 依赖 vLLM 主仓库的 Platform 接口与 CANN 运行时
graph LR
    VLLM["<b>vLLM 主仓库</b><br/>Serving Core + Platform Interface"]
    PLUGIN["<b>vllm-ascend</b><br/>AscendPlatform + Worker + Backend"]
    CANN["<b>CANN / ACL / HCCL</b><br/>昇腾运行时与算子库"]
    USER["用户部署环境"]

    USER --> VLLM
    USER --> PLUGIN
    PLUGIN --> VLLM
    PLUGIN --> CANN

    style VLLM fill:#e8f3ff,stroke:#4a90e2
    style PLUGIN fill:#fff4d6,stroke:#d99a00
    style CANN fill:#f3e8ff,stroke:#8a5cc7
```

主仓库和插件包之间大致是这样的分工：

| 能力 | vLLM 主仓库提供 | Ascend 插件实现 |
|---|---|---|
| 平台抽象 | `Platform` 接口和平台注册机制 | `AscendPlatform` |
| 模型接口 | 标准模型执行接口 | 尽量复用标准模型实现 |
| Attention | `AttentionBackend` 抽象和选择入口 | CANN 或 Ascend 专用 Attention |
| Worker | Worker 基类和执行生命周期 | NPU 设备初始化、执行和内存管理 |
| Kernel | 通用算子接口、扩展加载约定 | CANN Custom Ops、Ascend Kernel |
| 通信 | 分布式和 Device Communicator 抽象 | HCCL 等昇腾通信实现 |
| 数据类型 | 配置和能力查询接口 | NPU 支持的数据类型与限制 |
| 量化 | 量化配置和模型接口 | 昇腾量化 Kernel 与转换逻辑 |
| 内存 | KV Cache 抽象和缓存管理流程 | NPU 内存分配、显存/内存池适配 |
| 配置检查 | 通用配置校验入口 | NPU 特有约束和兼容性检查 |

Table: vLLM 主仓库与 Ascend 插件的分工

因此，“接入昇腾”绝不是简单地把：

```python title="接入昇腾不是加一个 if"
if device == "npu":
    ...
```

添加到几个文件里。

一个真正可用的昇腾后端，通常需要完成以下工作。

## 六、昇腾适配需要解决哪些问题？

### 1. 平台识别与注册

首先，vLLM 必须能够识别当前设备，并将其映射到 Ascend 平台实现。

平台对象需要提供基础信息，例如：

```python title="AscendPlatform 的基础信息"
class AscendPlatform(Platform):
    device_name = "npu"
    device_type = "npu"
```

但平台识别并不等于适配完成。它还需要解决：

- 如何检测 NPU 是否可用；
- 如何读取设备数量；
- 如何设置当前设备；
- 如何初始化 CANN 运行时；
- 如何让分布式进程看到正确的设备；
- 如何让 vLLM 在启动时加载正确的插件。

启动阶段的逻辑可以抽象为：

```mermaid
%% 图：平台识别与注册的启动时序：Runtime 查找平台，插件加载 AscendPlatform 并初始化 NPU Runtime，注册为 current_platform
sequenceDiagram
    participant User as 用户启动 vLLM
    participant Runtime as vLLM Runtime
    participant Registry as Platform Registry
    participant Plugin as vllm-ascend
    participant CANN as CANN Runtime

    User->>Runtime: 启动推理服务
    Runtime->>Registry: 查找可用平台
    Registry->>Plugin: 加载 AscendPlatform
    Plugin->>CANN: 初始化 NPU Runtime
    CANN-->>Plugin: 返回设备能力
    Plugin-->>Registry: 注册平台能力
    Registry-->>Runtime: current_platform = AscendPlatform
    Runtime->>Runtime: 创建 Worker、Engine 和 Backend
```

> **平台注册只解决“让系统看见这个硬件”，不代表底层算子、通信和模型执行都已经可用。**


### 2. Worker 与设备生命周期

Serving 核心通常不会直接操作每一种硬件的底层运行时，而是通过 Worker 负责：

- 设备初始化；
- 设备上下文建立；
- 模型加载；
- 权重搬运；
- 内存统计；
- 执行请求；
- 设备同步；
- 进程退出时资源释放。

昇腾 Worker 需要将这些流程映射到 NPU 和 CANN 的运行时模型中。

例如：

1. 通用 Worker 生命周期
2. NPU 设备选择
3. CANN Runtime 初始化
4. 模型权重加载到 NPU
5. 创建 NPU 内存池
6. 加载 CANN / Custom Ops
7. 执行模型
8. 同步与错误处理

这里最容易被低估的是“错误处理”和“同步语义”。

不同设备的执行可能是异步的，算子错误也可能延迟到同步点才暴露。因此，Worker 不能只完成基本的 `forward()` 调用，还需要适配：

- 设备同步方式；
- 异步执行异常；
- 内存不足错误；
- 设备复位或上下文失效；
- 多进程下的设备隔离；
- 进程退出时的资源清理。

### 3. Attention Backend

Attention 通常是昇腾适配中最关键的部分之一。

一个 Ascend Attention Backend 至少需要回答：

- 使用哪一种 CANN Attention 算子；
- 输入张量布局是什么；
- Q、K、V 的数据类型是什么；
- KV Cache 的布局如何组织；
- 如何支持 paged KV Cache；
- prefill 和 decode 是否使用不同 Kernel；
- 是否支持 sliding window；
- 是否支持 MLA 或其他特殊 Attention 结构；
- 不同 head size 是否都能运行；
- 不支持的配置如何回退。

抽象来看，调用路径可以是：

1. Attention Layer
2. AttentionBackend.forward()
3. Ascend Attention Backend
4. CANN / Custom Attention Operator
5. NPU Kernel

一个简化的后端结构可能如下：

```python title="AscendAttentionBackend 的简化结构"
class AscendAttentionBackend(AttentionBackend):

    @staticmethod
    def get_impl_cls():
        return AscendAttentionImpl


class AscendAttentionImpl:
    def forward(
        self,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
    ):
        # 根据 prefill/decode、KV Cache 布局等条件
        # 调用对应的 CANN 或自定义算子
        return ascend_attention_op(
            query=query,
            key=key,
            value=value,
            kv_cache=kv_cache,
            metadata=attn_metadata,
        )
```

真正的实现通常还需要处理张量布局转换、元数据构造和不同执行阶段的分派。

Attention Backend 并不是只实现一个数学公式。它必须适配 vLLM 的运行时语义：

1. 请求调度结果
2. Attention Metadata
3. Block Table / KV Cache 位置
4. Prefill 或 Decode
5. 设备专用 Attention Kernel

如果平台只实现了一个能够计算 Attention 的算子，但不能正确理解 vLLM 的 KV Cache block 布局，那么它仍然不能作为完整的 vLLM Attention Backend 使用。


### 4. KV Cache 与内存管理

vLLM 的 KV Cache 管理器通常应该保持平台无关。它负责的是逻辑 block：

- **逻辑层**
  - block 0、block 1、block 2……

但这些 block 最终如何落到 NPU 内存上，则需要平台和 Worker 共同完成。

昇腾适配需要处理：

- NPU 内存容量查询；
- KV Cache block 大小计算；
- Cache Tensor 的创建；
- Cache Tensor 的数据类型；
- Cache Tensor 的布局；
- block table 到设备 Tensor 的映射；
- 内存池或缓存分配器；
- 多卡场景下的内存隔离。

理想的分层是 KV Cache Manager → Worker → NPU Memory Allocator → Attention Kernel，各层只认识相邻一层。关键点在于：

> **KV Cache Manager 不应该知道 Ascend 的内存 API；Ascend Worker 也不应该重新实现一套 KV Cache 调度逻辑。**

如果这两个层次混在一起，未来接入另一种 NPU 时，就会再次出现核心逻辑复制。


### 5. 基础算子与自定义 Kernel

完整的模型执行不仅包含 Attention，还包括大量基础算子：

- RMSNorm；
- LayerNorm；
- RoPE；
- SiLU、GELU 等激活函数；
- Linear / GEMM；
- Quantization；
- MoE Router；
- Top-k；
- Expert 执行；
- Logits 计算；
- Sampling 前后的数据处理。

这些算子可能来自：

1. CANN 已有算子；
2. PyTorch NPU 算子；
3. vLLM 通用实现；
4. Ascend Custom Operator；
5. 针对特定模型或数据类型优化的专用 Kernel。

适配时不能只追求“能运行”，还需要确认：

- 算子是否支持目标数据类型；
- 输入输出布局是否一致；
- 是否产生隐式数据类型转换；
- 是否存在 CPU 回退；
- 是否引入不必要的设备同步；
- 是否支持动态 shape；
- 是否适合 decode 阶段的小 batch 场景。

例如，一个算子即使功能正确，但每次执行都触发设备同步，也可能严重拖慢 token 生成速度。

因此，算子适配需要同时验证五件事：

1. 数值正确；
2. 形状正确；
3. 设备放置正确；
4. 异步执行正确；
5. 性能可接受。

### 6. 量化支持

量化是硬件适配中非常容易产生差异的部分。

同一种量化名称，在不同硬件平台上可能对应不同实现：

- 权重存储格式
- 激活量化格式
- 缩放因子布局
- 反量化位置
- 矩阵乘法 Kernel
- KV Cache 数据类型

因此，昇腾平台需要明确支持哪些量化方式，以及每一种量化方式对应什么实现。

平台层可以提供能力查询：

```python title="get_supported_quantization 能力查询"
@classmethod
def get_supported_quantization(cls):
    return {
        "w8a8",
        "w8a16",
        # 具体能力取决于硬件、CANN 和插件版本
    }
```

然后在模型加载或配置检查阶段提前拒绝不支持的组合，而不是等到运行中才失败：

1. 模型要求：某种量化格式
2. 平台能力检查
3. 支持 → 选择对应 Kernel
4. 不支持 → 明确报错或选择兼容路径

这也是硬件抽象的重要价值：

> **把硬件限制变成可查询、可验证的能力，而不是隐藏在深层 Kernel 错误中。**


### 7. 分布式通信与并行策略

单卡推理只是硬件适配的一部分。大模型部署经常需要：

- Tensor Parallel；
- Pipeline Parallel；
- Data Parallel；
- Expert Parallel；
- 多进程多卡执行；
- 节点间通信。

在 NVIDIA 环境中，常见通信组件是 NCCL；在昇腾环境中，则需要对接 HCCL 或相应的通信实现。

昇腾插件需要处理：

- 通信后端初始化；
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

- CudaPlatform：→ CudaCommunicator → NCCL
- AscendPlatform → AscendCommunicator → HCCL

如果通信层没有正确适配，模型可能单卡正常、多卡却出现：

- 初始化失败；
- rank 卡死；
- 输出不一致；
- 通信性能异常；
- 进程无法正常退出。

所以，硬件适配的验证范围必须覆盖单卡和多卡。

## 七、OOT 适配的边界：不是“主仓库完全不用改”

“Out-of-Tree”经常被简化成一句话：

> 安装插件就可以支持新硬件，主仓库一行代码都不用改。

这句话表达了 OOT 的目标，但从工程角度看需要更谨慎。

OOT 能否做到真正独立，取决于主仓库是否已经提供足够稳定的扩展点，包括：

- Platform 接口；
- 平台注册机制；
- Attention Backend 接口；
- Worker 基类；
- Device Communicator 接口；
- Kernel 导入约定；
- 配置检查入口；
- 模型执行接口；
- KV Cache 和内存管理边界。

如果某项能力还没有抽象出来，插件就可能需要：

- 提交主仓库补丁；
- 扩展新的注册点；
- 临时使用兼容层；
- 等待上游版本提供接口；
- 针对不同 vLLM 版本维护不同分支。

因此，更准确的表述是：

> **OOT 把硬件实现从主仓库中隔离出来，但它仍然依赖主仓库提供稳定的扩展契约。**

这也是为什么平台适配不只是“写一个 `AscendPlatform` 类”。它还需要持续跟踪：

- vLLM 内部接口变化；
- Attention Metadata 变化；
- Worker 生命周期变化；
- KV Cache 布局变化；
- 分布式接口变化；
- PyTorch 和 CANN 版本兼容性；
- 不同硬件型号的能力差异。

一个成熟的 OOT 插件，实际上是一个独立的适配层和发行生态。

## 八、一次请求在异构硬件上的执行路径

把前面的模块组合起来，可以得到一个更完整的请求执行路径：

```mermaid
%% 图：一次请求在异构硬件上的执行路径：设备无关的 Core 下发 SchedulerOutput，Platform Worker 与 Attention Backend 落到设备
sequenceDiagram
    participant Core as Engine / Scheduler / KV Cache Manager<br/>（设备无关）
    participant Worker as Platform Worker<br/>（设备生命周期）
    participant Attn as Attention Backend<br/>（平台专用）
    participant Device as GPU / NPU

    Core->>Core: 排队、分配 KV Block、生成执行计划
    Core->>Worker: 下发本轮 SchedulerOutput（只有 block id 与 token id）
    Worker->>Device: 执行 Embedding / GEMM / Norm 等通用算子
    Worker->>Attn: 执行 Attention
    Attn->>Device: 调用平台专用 Attention Kernel
    Device-->>Attn: 返回 Attention 结果
    Device-->>Worker: 返回 logits
    Worker-->>Core: 返回 ModelRunnerOutput（token id）
    Core->>Core: 更新 KV Cache 状态、返回 token
```

在这条路径中：

- API 层不关心设备；
- Engine 不关心设备；
- Scheduler 不关心设备；
- KV Cache Manager 不关心设备；
- Worker 负责设备生命周期；
- Attention Backend 负责关键 Attention 实现；
- Platform 负责能力查询、扩展加载和平台组件选择。

这就是硬件解耦真正想要达到的效果：

> **上层流程保持稳定，底层实现可以替换。**

## 九、如何判断硬件适配是否真正做到了解耦？

### 1. 检查一：Serving 核心是否出现设备判断？

重点搜索：

- is_cuda()
- is_ascend()
- is_rocm()
- device.type == ...

如果这些判断大量出现在 Scheduler、请求状态机和 KV Cache 逻辑中，说明硬件边界可能已经被突破。

### 2. 检查二：平台能力是否可以被查询？

例如：

```python title="平台能力的查询入口"
current_platform.get_attn_backend_cls(...)
current_platform.get_device_communicator_cls()
current_platform.import_kernels()
current_platform.check_and_update_config(...)
```

如果上层必须自己判断“这个芯片是否支持某算子”，说明能力抽象还不够完整。

### 3. 检查三：不支持的配置是否能提前失败？

> [!NOTE] Java 经验参照：fail-fast 只能盖住一半
>
> 「不支持的组合在启动时就报错，而不是跑到一半才炸」是熟悉的 fail-fast：构造时校验完参数，之后的调用就不用再防。这里只能做到一半，因为**这一类系统里的「不支持」有两种**。一种是真的不支持——某个 attention 后端在这块芯片上没有实现，启动时查一下能力就能挡住，这正是本节要求的那种检查。另一种是支持但很慢——算子有一份通用实现能跑出正确结果，只是比特化实现慢一个量级；这种情况下没有任何异常可抛，启动检查也不该拦它（拦了就没法先跑通再优化）。所以这套机制的验收必须分成两条：第九章前四条查「能不能挡住真的不支持」，最后一条查「跑起来之后是不是只是能跑」。后一条没有自动化办法，只能跑基准。


理想情况是：

1. 启动阶段发现不支持
2. 给出明确错误信息

而不是：

1. 服务启动成功
2. 请求执行到某个深层 Kernel 时崩溃

### 4. 检查四：插件是否能独立演进？

一个好的 OOT 适配应该能够：

- 独立发布；
- 独立测试；
- 独立适配硬件驱动和算子库版本；
- 尽量减少对主仓库的侵入；
- 在主仓库升级时有清晰的兼容边界。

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

这一章最重要的结论可以概括为三句话。

第一：

> **Serving 核心应该依赖抽象能力，而不是依赖具体芯片。**

第二：

> **Platform 是硬件能力中心，但不是所有底层组件的唯一调用父类。**

Attention Backend、Kernel、通信组件、Worker 和平台扩展，都可能从 Platform 获取能力或被 Platform 直接派发。

第三：

> **Out-of-Tree 让硬件适配可以独立演进，但前提是主仓库提供稳定的扩展契约。**

因此，vLLM 的硬件解耦并不是简单地增加几个平台类，而是建立了多层边界——Serving Core / 抽象契约 / 平台实现 / 硬件运行时 / Kernel。最终，硬件差异应该停留在最底层：

1. 芯片差异
2. 运行时差异
3. 平台实现差异
4. Backend / Worker / Kernel 差异
5. Serving 核心保持稳定

这正是一个高性能推理框架面对异构硬件时最重要的架构能力：

> **让底层硬件快速变化，让上层 Serving 逻辑尽量不变。**

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

**硬件平台**

| 想看什么 | 从哪开始 |
|---|---|
| **平台抽象接口（本章核心）** | `vllm/platforms/interface.py` |
| CUDA 平台实现 | `vllm/platforms/cuda.py`（注意 `import_kernels()` 与 `get_attn_backend_cls()` 是**两条并行路径**） |
| 其他平台 | `vllm/platforms/`（`rocm.py`、`xpu.py`、`cpu.py`） |
| Attention 分派点 | `vllm/v1/attention/selector.py` |

Table: 硬件平台源码导航

</details>

## 十一、自测

1. `Platform` 接口大致回答哪几类问题？举四个方法。

   <details markdown="1"><summary>答案</summary>

   设备与内存（`get_device_name`、`get_device_total_memory`、`empty_cache`）、能力选择（`get_attn_backend_cls`、`get_device_communicator_cls`、`get_worker_cls`）、配置校正（`check_and_update_config`：不支持的选项在启动时改掉）、运行时细节（`inference_mode`、seed、`is_pin_memory_available`）。

   </details>

2. Attention Backend 为什么不是 Platform 的子类，而是被 Platform“派发”？

   <details markdown="1"><summary>答案</summary>

   一个平台可以有多个 backend（CUDA 上 FlashAttention / FlashInfer / Triton / MLA 各一个），backend 的接口（元数据构建、prefill / decode 的 forward、支持的 head dim 与 dtype）与平台无关；Platform 只负责按条件选一个类，实现树独立——否则每个 backend 都要继承平台、组合爆炸。

   </details>

3. 一个新硬件厂商想让 vLLM 跑在自己的芯片上，最少要提供什么？要改 vLLM 主仓库吗？

   <details markdown="1"><summary>答案</summary>

   一个 `Platform` 子类（设备信息、能力选择、配置校正）、一个 Worker / ModelRunner（或复用通用的）、至少一个 Attention Backend、一个 device communicator、以及算子（自定义 kernel 或退回 PyTorch 实现）；经 entry point（`vllm.platform_plugins`）注册即可，不改主仓库。

   </details>

4. 如果调度器代码里出现 `if current_platform.is_cuda(): ...`，说明什么问题？该怎么改？

   <details markdown="1"><summary>答案</summary>

   芯片差异漏进了 Serving Core；应把差异下沉——让 Platform 暴露一个能力（如“是否支持 xxx”、“KV 块字节数”），调度器只读能力值，或在 `check_and_update_config` 里提前把配置改成该平台支持的形态。

   </details>

5. “Out-of-Tree 的前提是主仓库提供稳定的扩展契约”——契约不稳定会发生什么？vLLM 怎么缓解？

   <details markdown="1"><summary>答案</summary>

   每次主仓库改接口，所有插件同时坏、厂商被迫跟版本；缓解：把接口收敛到少数抽象基类并版本化、为插件提供通用的 Worker / ModelRunner 与 PyTorch fallback 算子减少必须实现的面、CI 里跑插件的冒烟测试。

   </details>

[^q0]: 让芯片差异停在最底层，靠多层边界：Serving Core（Scheduler、KVCacheManager、请求生命周期）只依赖抽象能力；抽象契约（`Platform` 接口、Attention Backend 接口、通信组件接口、Worker 接口）定义能力而不定义实现；平台实现（CUDA / ROCm / TPU / XPU / out-of-tree 插件）各自满足契约。三句话：**Serving 核心依赖抽象能力而不依赖具体芯片**——调度器问「一块 KV 多少字节、支持哪种 backend、能不能 CUDA Graph」，不问「是不是 NVIDIA」（[第二章](#二一条设计原则硬件适配不能污染-serving-核心)）；**Platform 是硬件能力中心但不是所有底层组件的唯一父类**——Attention Backend、Kernel、通信组件、Worker 从它获取能力或被它派发（`get_attn_backend_cls`、`get_device_communicator_cls`、`get_worker_cls`），各自有独立的接口与实现树（[第三章](#三platform硬件能力的统一来源)、[第四章](#四platformattention-backend-与-kernel-backend-的真实关系)）；**Out-of-Tree 让硬件适配独立演进**，插件经 entry point 注册 Platform，前提是主仓库提供稳定的扩展契约（[第五](#五out-of-tree-插件架构把新硬件放到主仓库之外)至[七章](#七oot-适配的边界不是主仓库完全不用改)）。做不到时的症状：`if is_cuda()` 散落在调度器与 KV 管理里——那是边界漏了（[第九章](#九如何判断硬件适配是否真正做到了解耦)）。
