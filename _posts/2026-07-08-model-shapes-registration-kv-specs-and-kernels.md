---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（14）：模型形态的扩展：模型注册、KV 规格与 kernel
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-07-08
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **NOTE** 本文基于 vLLM v0.35.0（tag `4cc0dd4`, 2026-12-08）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

一个推理引擎要承受四种外部变化：输入、输出、模型、硬件。前两种是**请求级**的变化，同一个 batch 里每个请求都可能不同，[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)和[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html)已经讲过。后两种是**部署级**的变化，一个实例启动时就定下：这一篇讲模型，下一篇[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)讲硬件。

新模型出得很快，每一个都可能和上一个不一样：

- 有的只是换了归一化的位置，或者权重换了名字；
- 有的改了 KV Cache 里存的东西，例如 DeepSeek 的 MLA 存的是压缩后的 latent，Mamba 类的层存的是一份定长的状态；
- 有的带来新的量化格式，原来的 kernel 读不了。

第一种写一个模型文件就够，甚至一行代码都不用写。第二种要动调度器和显存账。第三种每个硬件平台都要给一份实现。本篇的核心问题是：

> **一个新模型和已有的模型不一样，vLLM 要改哪一层？怎样让这处差异停在尽可能小的范围里？[^q0]**

答案是按差异的性质分三层：

- **模型层**接住「算什么」的差异：结构、权重名字、权重布局。
- **运行时层**接住「状态长什么样」的差异：一页 KV 多大，由哪种规则分配和回收。
- **算子层**接住「怎么算」的差异：Attention 后端、自定义算子、量化方法。

## 一、总览：一处模型差异停在哪一层

### 1. 本篇的主线

一处差异从上往下走，停得越靠上，接入越便宜：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一处模型差异往下走，停在哪一层
flowchart TB
    D["<b>一处模型差异进来（第二章）</b><br/>• 结构变了：新的归一化、新的位置编码<br/>• 状态变了：MLA、滑窗、Mamba 的递归状态<br/>• 执行方式变了：新量化格式、新 kernel"] -- "先看模型层能不能接住" --> L1["<b>第一层：模型层（第三章）</b><br/>• 改的模块：Model<br/>• 找到模型类：注册表、三种来源、能力协议<br/>• 装进权重：改名、合并、按 rank 切片<br/>• 最便宜：不碰调度、也不碰显存账"]
    L1 -->|"差异还改了「状态长什么样」"| L2["<b>第二层：运行时层（第四章）</b><br/>• 改的模块：KVCacheManager、Scheduler、ModelRunner<br/>• 状态怎样声明：一页多大、归哪个 manager 管<br/>• 状态怎样传进来：forward context<br/>• 最贵：控制面和数据面要一起改"]
    L2 -->|"差异还改了「怎么算」"| L3["<b>第三层：算子层（第五章）</b><br/>• 改的模块：Attention Backend、kernel<br/>• Attention 后端、CustomOp、量化方法<br/>• 对上层不可见，但每个平台都要给一份"]
    L3 -- "三层都接住了，还差性能" --> SPEC["<b>抽象的边界：仍需特化 kernel（第六章）</b><br/>• 通用实现保证能跑，特化 kernel 保证跑得快<br/>• 新模型按硬件分目录，各写一份"]
    SPEC -- "分层与边界清楚了，排成施工顺序" --> OK["<b>接入一个新模型的完整路径（第七章）</b><br/>• 先试 Transformers backend，不行再写模型文件<br/>• 验收阶梯：每级只加一个变量<br/>• 接不上时按层次定位"]
    OK -- "用一个真实架构对照三层" --> DS["<b>DeepSeek V3 和 V4 落在哪几层（第八章）</b><br/>• MLA：latent cache 改了 KV 规格与 attention 后端<br/>• MoE：逐 token 路由落到并行配置与 fused MoE kernel<br/>• MTP：多步候选与验证落到注册表、调度预算与采样<br/>• V4：几个 token 合存一格，一层有几种缓存"]
    classDef chg fill:#f5f5f5,stroke:#616161;
    classDef l1 fill:#e8f5e9,stroke:#2e7d32;
    classDef l2 fill:#fff8e1,stroke:#f9a825;
    classDef l3 fill:#ffebee,stroke:#c62828;
    classDef out fill:#e3f2fd,stroke:#1565c0;
    class D chg;
    class L1 l1;
    class L2 l2;
    class L3 l3;
    class OK,SPEC,DS out;
```

**说明**：

- **一处模型差异进来**（[第二章](#二模型差异从哪来穿过哪几层)）：模型之间到底哪里不同，每种不同穿过哪几层，做成一张矩阵。
- **模型层**（[第三章](#三模型层找到模型类装进权重)）：做两件事，先按架构名找到模型类，再把 checkpoint 里的权重装进去。大多数新模型停在这里。
- **运行时层**（[第四章](#四运行时层状态怎样声明怎样传进来)）：模型声明自己需要什么状态，运行时负责分配，并在每一步把状态交给 attention。
- **算子层**（[第五章](#五算子层attention-后端customop-与量化方法)）：换一个 kernel 有三个入口。模型文件看不到这一层的变化。
- **抽象的边界**（[第六章](#六抽象的边界仍需特化-kernel)）：三层都接住了，模型能跑，但不一定跑得快。这时按硬件单独写一份实现。
- **完整路径**（[第七章](#七接入一个新模型的完整路径)）：把三层排成施工顺序：先试、再写、逐级验收，接不上时按层定位。
- **DeepSeek 对照**（[第八章](#八deepseek-v3-和-v4-落在哪几层)）：MLA、MoE、MTP 各穿过几层，一一对应到源码；再看 V4 又改了什么。

### 2. 三层对应整体架构里的哪些模块

[《vLLM 整体架构》](/vllm-architecture-overview.html)也分了三层：Frontend、Engine、Worker。那里按**谁来做**分：处理文本的、做决策的、在 GPU 上算的。本篇按**一处差异要改哪些代码**分。两种分法的对应关系画在 L0 总图上：

![三层各改 L0 总图里的哪些模块：Model 是模型层，Scheduler、KVCacheManager、ModelRunner 是运行时层，Attention Backend 是算子层](/img/in-post/model-shapes-layers-on-l0.svg)

| 本篇的层 | 要改的模块 | 在整体架构的哪一层 | 接入代价 |
|---|---|---|---|
| 模型层 | Model | Worker | 最低：写一个模型文件，登记一行 |
| 运行时层 | Scheduler、KVCacheManager | Engine（控制面） | 最高：控制面和数据面要一起改 |
| | ModelRunner、GPU 显存 | Worker（数据面） | |
| 算子层 | Attention Backend、kernel | Worker | 中等：接口不变，但每个硬件平台都要一份 |

Table: 模型层、运行时层、算子层与整体架构的对应

**说明**：

- **运行时层横跨两边**，所以最贵。以 MLA 为例：Worker 按新的形状分配张量，调度器按新的页大小算「还能放多少 block」。两边算的不一样，就会写错位置或者爆显存。
- **Frontend 不在这三层里**。新模型常常还要配一套 chat template 和工具调用格式，它们在 API 进程里处理，和模型怎样计算无关，见[《从 messages 到 token》](/messages-to-tokens-chat-template.html)和[《从 token 到响应》](/tokens-to-response-output-parsing.html)。

### 3. 接入一个模型时产生的几个对象

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 本篇章节 |
|---|---|---|---|---|
| `ModelConfig`：收敛后的模型配置 | 启动时读 `config.json` 与命令行 | 主进程创建，再发给各 Worker | 整个实例 | 第三章第 1 节 |
| `_ModelInfo`：模型支持哪些能力 | 注册表**在一个子进程里**探测 | 主进程 | 整个实例，并缓存在磁盘上 | 第三章第 1 节 |
| 模型类 | Worker 进程才 import | 只在 Worker | 整个实例 | 第三章第 1 节 |
| `WeightsMapper`：权重改名规则 | 模型类自带 | Worker | 主要用在装权重时；LoRA、量化也用它对名字 | 第三章第 2 节 |
| `KVCacheLayerConfig`：每层的 KV 规格 | 每个 attention 层声明，启动时汇总 | 两侧都要：调度器据此管 block，Worker 据此分配张量 | 整个实例 | 第四章第 1 节 |
| forward context：这一步的 attention 参数 | ModelRunner 每步放进去 | Worker | **一步** | 第四章第 2 节 |
| Attention 后端 | attention 层构造时选定 | Worker | 整个实例 | 第五章第 1 节 |

Table: 接入一个模型时产生的对象及其生命周期

**说明**：

1. **主进程不 import 模型类**。它只解析配置、查注册表，所以注册表要能在不 import 模型的前提下回答「支不支持」。
2. **只有 forward context 每步重建**。模型的 `forward` 只收 token id 和位置，其余运行时信息都从这个上下文里取，模型文件因此不用知道调度和 KV 的细节。

### 4. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 模型差异 | 模型之间哪里不同<br/>每种差异穿过哪几层（矩阵） |
| 三 | 模型层 | 找到模型类：`ModelConfig`、注册表、三种来源、能力协议<br/>装进权重：加载步骤、改名合并、按 rank 切片 |
| 四 | 运行时层 | 状态怎样声明：KV 规格<br/>状态怎样传进来：forward context |
| 五 | 算子层 | 三个入口：Attention 后端、`CustomOp`、量化方法<br/>编译的边界 |
| 六 | 抽象的边界 | 通用实现与特化实现的取舍<br/>Qwen3.5 按硬件各写一份 |
| 七 | 完整路径 | 先试再写、模型文件要提供什么<br/>验收阶梯、发布门槛、按现象定位 |
| 八 | DeepSeek 对照 | V3 的 MLA、MoE、MTP 各落在哪几层，V4 又改了什么 |
| 九 | 本文小结 | 三层与各个扩展点 |
| 十 | 自测 | 7 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、模型差异：从哪来，穿过哪几层

### 1. 结构相近，实现不同

主流 LLM 的骨架都是 embedding、若干层 Transformer block、LM head，每一层里是 attention、MLP 和归一化。差异在每个部件的具体做法上：

| 部件 | 有哪些做法 |
|---|---|
| Attention | MHA / GQA / MQA / MLA / 滑动窗口 / 线性注意力 |
| 位置编码 | RoPE 及各种长上下文缩放 / M-RoPE / ALiBi |
| 归一化 | LayerNorm / RMSNorm；放在前面、后面，或给 q、k 也加一层 |
| MLP | Dense / MoE，路由规则各不相同 |
| 激活函数 | GELU / SiLU / SwiGLU / GeGLU |
| 缓存的状态 | 完整的 K、V / latent（MLA）/ 定长状态（Mamba 类） |
| 额外的头 | MTP 头、EAGLE 头 |
| 权重 | 名字、是否合并存放、量化格式 |

Table: 模型实现上的差异

v0.35.0 的注册表里有四百多个架构名，`vllm/model_executor/models/` 下有近三百个 Python 文件。vLLM 要做的是：**Continuous Batching 和 PagedAttention 这套通用框架不动，让每个模型的特殊部分各自找到落脚的地方。**

### 2. 一处差异穿过哪几层

同一个 attention，论文里是一串矩阵运算：算出 Q、K、V，计算 $$QK^\top$$，缩放、加 mask、softmax，再乘 V。放进推理引擎以后，它还要面对：这一步哪些请求在 Prefill、哪些在 Decode，每条序列多长，KV 分散在哪些 block 里，几张卡怎样切，用什么量化，当前硬件有哪些 kernel。所以一处模型差异常常不止改公式，还会往下穿：

| 模型变化 | 模型层 | 运行时层 | 算子层 |
|---|---|---|---|
| 换激活函数、归一化位置 | 组合公共层：`SiluAndMul`、`RMSNorm`、`*ParallelLinear` | 不动 | 没有现成算子时，新增一个 `CustomOp` |
| 权重改名、合并、打包 | `hf_to_vllm_mapper`、`packed_modules_mapping` | 不动 | 打包的权重在 `process_weights_after_loading` 里转成 kernel 要的格式 |
| 换 attention 变体：GQA、滑动窗口 | `Attention(num_kv_heads=…, per_layer_sliding_window=…)` | 滑窗层交给 `SlidingWindowManager` 管理 | `get_attn_backend` 按 head_size、是否滑窗等条件选后端 |
| MLA | `DeepseekV2MLAAttention` | `MLAAttentionSpec`：每 token 1 个「头」× 576 维 | 一组 MLA 后端，Prefill 和 Decode 走不同的计算路径 |
| 混合模型：部分层是 Mamba 类 | 声明 `IsHybrid` | `MambaSpec`：定长状态，由 `MambaManager` 管理 | Mamba 算子，也是编译时的切图点 |
| MoE | 路由器 `GateLinear` + `FusedMoEFactory` | EP 分组、EPLB（专家负载均衡） | fused MoE kernel、跨卡的 dispatch / combine |
| MTP 等预测头 | 独立的 draft 模型类 | draft token 进预算、预留 lookahead 槽位、按接受数回退 | `RejectionSampler` |
| 新量化格式 | 不改 | 只有 KV 量化要改缓存的 dtype | `QuantizationConfig` + `LinearMethodBase` + kernel |

Table: 模型变化 × 三层：每种变化在 vLLM 里要动的对象

**说明**：

- **前三行便宜**：停在模型层，或者往下只是多选一个已有的管理器、后端。
- **MLA、混合模型贵**：状态的形状变了，显存怎么分、调度器怎么算账都要跟着变。
- **MoE、MTP 改的是一步怎样执行**：MoE 牵动并行和通信，MTP 让一步产出多个候选 token。
- **新量化格式只在算子层**：线性层的输入输出形状不变，上面两层看不出区别。

## 三、模型层：找到模型类，装进权重

模型层要回答两个问题：用哪个类来建这个模型，checkpoint 里的权重怎样放进去。它们分在两类进程里：

```mermaid
%% 图：一个模型从 checkpoint 到分配 KV 之前：主进程只解析配置，Worker 进程才 import 模型、建结构、装权重
flowchart LR
    subgraph P1["主进程：解析配置，不 import 模型文件"]
        direction TB
        CFG["<b>ModelConfig</b><br/>• 读 config.json 与命令行参数<br/>• architectures、dtype、max_model_len"]
        INS["<b>注册表：inspect_model_cls</b><br/>• 按 architectures 查注册表<br/>• 在子进程里检查能力，得到 _ModelInfo"]
        INFO["<b>ModelConfig 的能力位</b><br/>• 生成还是 pooling、是否 hybrid<br/>• 不支持 PP 却开了 PP：启动即报错"]
        CFG --> INS --> INFO
    end
    subgraph P2["每个 Worker 进程：建模型、装权重"]
        direction TB
        LM["<b>GPUModelRunner.load_model</b><br/>get_model_loader(load_config)"]
        INIT["<b>initialize_model</b><br/>• resolve_model_cls：这时才 import 模型文件<br/>• model_class(vllm_config=…, prefix=…)"]
        LW["<b>model.load_weights(weights)</b><br/>• AutoWeightsLoader + WeightsMapper 改名<br/>• 每个参数的 weight_loader 切出本 rank 的一片"]
        POST["<b>加载后处理</b><br/>• 有参数没被加载就报错<br/>• process_weights_after_loading：转成 kernel 格式"]
        WRAP["<b>按能力包装</b><br/>• 开了 LoRA：load_lora_model<br/>• 开了投机解码：speculator.load_model<br/>• MoE 开了 EPLB：登记负载均衡"]
        SPEC["<b>get_kv_cache_layer_configs</b><br/>逐个 attention 层收集 KV 规格"]
        LM --> INIT --> LW --> POST --> WRAP --> SPEC
    end
    P1 --> P2
```

### 1. 找到模型类

#### 1.1 读配置：ModelConfig

`ModelConfig`（`vllm/config/model.py`）把 `config.json` 和命令行参数合成一份统一的配置[^q1]：

- 架构名 `architectures`、`model_type`
- 用途：生成、pooling，还是给别的模型当 draft
- dtype、量化方式、最大上下文长度
- 和并行有关的派生量，例如每张卡几个 attention 头

模型支持哪些能力也从这里读。`ModelConfig` 向注册表要一份 `_ModelInfo`，`is_hybrid`、`has_inner_state` 等属性都来自它。之后所有模块只看 `ModelConfig`，不再各自解释 `config.json`。

#### 1.2 按架构名查注册表

架构名就是 `config.json` 里 `architectures` 字段的值，例如 `Qwen3ForCausalLM`。注册表（`vllm/model_executor/models/registry.py` 的 `_VLLM_MODELS`）按架构名记一对（模块名，类名）[^q2]：

```python title="vllm/model_executor/models/registry.py（节选）：同一张表，三种去处"
_TEXT_GENERATION_MODELS = {
    # !ref reg-native
    "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
    # !ref reg-hw
    "DeepseekV4ForCausalLM": ("vllm.models.deepseek_v4", "DeepseekV4ForCausalLM"),
    # ……
}

_TRANSFORMERS_SUPPORTED_MODELS = {
    # !ref reg-tf
    "LlamaForCausalLM": ("transformers", "TransformersForCausalLM"),
    # ……
}
```

一个架构名会落到三种实现之一：

| 来源 | 例子 | 代码在哪 | 适合 |
|---|---|---|---|
| [专用实现](#reg-native) | `Qwen3ForCausalLM` | `vllm/model_executor/models/qwen3.py` | 所有平台共用一份，需要自己控制结构 |
| [按硬件分目录的实现](#reg-hw) | `DeepseekV4ForCausalLM` | `vllm/models/deepseek_v4/` 下的 `nvidia`、`amd` 等子目录 | 追求极限性能的大模型（[第六章](#六抽象的边界仍需特化-kernel)） |
| [Transformers backend](#reg-tf) | `LlamaForCausalLM` | 模型代码在 Transformers 库，vLLM 只负责替换部件 | 结构常规的模型 |

Table: 模型实现的三种来源

不在表里的模型也有两条路：

- **自己登记**：在插件里调用 `ModelRegistry.register_model("XxxForCausalLM", "my_pkg.xxx:XxxForCausalLM")`。
- **什么都不做**：vLLM 自动尝试 Transformers backend。

#### 1.3 查能力和拿到类是两步

注册表里只有模块名和类名，查表时还没有 import 模型文件。什么时候 import，要看是谁在查：

```mermaid
%% 图：从架构名到模型类：能力检查在子进程里做，真正建模型时才 import
flowchart TB
    ARCH["<b>hf_config.architectures</b><br/>例如 Qwen3ForCausalLM"] --> INTREE{"model_impl 是什么，<br/>架构名在不在注册表？"}
    INTREE -->|"指定 transformers，<br/>或 auto 且不在表里"| TF["<b>_try_resolve_transformers</b><br/>• 用 Transformers 库的类或 auto_map<br/>• 要求模型代码兼容 vLLM 的 attention"]
    INTREE -->|"在表里"| NORM["<b>_normalize_arch</b><br/>XxxForSequenceClassification 等<br/>后缀变体回到基础架构名"]
    INTREE -->|"都找不到"| ERR["<b>_raise_for_unsupported</b><br/>• 旧版支持过：提示最后可用的版本<br/>• 有插件：提示装哪个插件"]
    TF --> LAZY
    NORM --> LAZY["<b>_LazyRegisteredModel</b><br/>只记模块名和类名，还没有 import"]
    LAZY -->|"主进程：inspect_model_cls"| CACHE{"磁盘上有 _ModelInfo 缓存，<br/>且源码 hash 一致？"}
    LAZY -->|"Worker：resolve_model_cls"| LOAD["<b>import 模型文件，拿到类</b><br/>→ initialize_model"]
    CACHE -->|"是"| MI["<b>_ModelInfo → ModelConfig</b><br/>supports_pp、is_hybrid 等"]
    CACHE -->|"否"| SUB["<b>_run_in_subprocess</b><br/>在子进程里 import 并检查能力"]
    SUB -->|"写回缓存"| MI
    classDef lazy fill:#fff3e0,stroke:#e65100;
    classDef info fill:#e3f2fd,stroke:#1565c0;
    class LAZY,SUB lazy;
    class MI,LOAD info;
```

**说明**：

- **主进程查能力**。它只需要知道「支不支持 PP、是不是 hybrid」，拿到 `_ModelInfo` 就够了。
- **Worker 拿到类**。它要真正建模型，这时才 import 模型文件。
- **检查放在子进程里**，因为 import 模型文件可能顺带初始化 CUDA。结果按源码 hash 缓存在磁盘上，下次启动不用重做。

> [!NOTE] Java 经验参照：探测要放到子进程里
>
> 按名字查一张注册表、惰性加载实现，和 ServiceLoader / SPI 是同一个做法：扫描时只读元数据，用到才实例化。这里多了一条 JVM 世界没有的约束：主进程一旦初始化过 CUDA，再 fork 出的子进程就不能用 CUDA，会报 `Cannot re-initialize CUDA in forked subprocess`。主进程只想知道「支不支持」，不值得冒这个险，所以把 import 放进一个用完就退出的子进程，只把结论传回来。

#### 1.4 Transformers backend：换掉现成模型的部件

Transformers 库里已经有几乎所有开源模型的 PyTorch 实现，但它们直接拿来服务很慢：q、k、v 各乘一次，不会切到多张卡，也不认识 paged KV。Transformers backend 的做法是**保留原来的模型代码，把里面慢的部件逐个换成 vLLM 的**。v0.35.0 里 Llama、Qwen2、Phi3、OLMo 等 46 个架构登记的就是这条路。

以 Llama 为例，每个部件怎样认出来、换成什么：

![Transformers backend 怎样把 Llama 换成 vLLM 的模块：q、k、v 三个 Linear 合成 QKVParallelLinear，attention 函数换成 vLLM 的 Attention 层](/img/in-post/model-shapes-transformers-backend.svg)

具体过程（`vllm/model_executor/models/transformers/base.py`）：

1. **建一个空壳**：在 meta device 上用 `AutoModel.from_config` 建出原来的模型。meta device 上的张量只有形状、没有数据，不占显存。
2. **逐个模块替换**：`recursive_replace` 走遍所有子模块。词表 embedding、`nn.Linear` 这类按类型直接换；q、k、v 合并这类要看计算关系，由一组 **Fuser**（同目录的 `fusers/`）识别。
3. **Fuser 看的是计算图，不是名字**。例如 `QKVFuser` 先用 `torch.fx` 把模块的 `forward` 记成一张图，再找「同一个输入恰好进了三个 Linear」。三个里输出更宽的是 q，另外两个是 k、v；三个一样宽时，按先后顺序当作 q、k、v。找到以后，它把 `forward` 里的三次调用改写成一次 `qkv_proj(x)` 再切开。
4. **接上 attention**：`_create_attention_instances()` 给每层建一个 vLLM 的 `Attention`，再把配置里的 `_attn_implementation` 设成 `"vllm"`。Transformers 的模型代码会按这个名字查 attention 函数，查到的是 vLLM 注册的 `vllm_attention_forward`，它转手调用 vLLM 的 `Attention` 层。
5. **生成改名规则**：每合并一组权重，就登记一条「`q_proj` 装到 `qkv_proj` 的 q 段」这样的规则，加载权重时用（见[第 2 节](#2-装进权重)）。

**说明**：

- **性能**：换完以后用的是同样的并行线性层、同样的 Attention 后端，官方文档的说法是性能应与专用实现相同。
- **怎样确认走了这条路**：打印模型类名，以 `Transformers` 开头就是。
- **对模型代码的要求**：attention 必须通过 Transformers 的 attention 接口（`ALL_ATTENTION_FUNCTIONS`）调用，每层要有唯一的 `layer_idx`。自己手写 softmax 的模型换不了。
- **认不出来的后果**：没有声明 TP 切分计划、Fuser 又没认出的 `nn.Linear`，会换成每张卡都存一整份的 `ReplicatedLinear`，能跑，但不省显存。

#### 1.5 能力协议：模型声明支持哪些功能

找到类以后，引擎还要知道它支持哪些功能[^q3]。vLLM 没有让所有模型继承一个大基类，而是用一组小接口（Python 的 `Protocol`，在 `vllm/model_executor/models/` 的 `interfaces_base.py` 和 `interfaces.py`）。`Qwen3ForCausalLM` 的类头就是它的能力清单：

```python title="vllm/model_executor/models/qwen3.py（节选）"
class Qwen3ForCausalLM(
    LocalArgmaxMixin,
    nn.Module,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle,
    SupportsEagle3,
    SupportsQuant,
):
    # !ref packed-mapping +3
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    # !ref embedding-modules +3
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }
```

声明 `SupportsLoRA`，就要提供[融合层由哪几个原始层组成](#packed-mapping)和[哪些是 embedding](#embedding-modules)。主要的协议：

| 协议 | 模型要提供 | 谁检查 | 声明后引擎做什么 |
|---|---|---|---|
| `VllmModel` | `__init__(*, vllm_config, prefix)`、`embed_input_ids`、`forward(input_ids, positions, …)` | 注册表检查签名 | 当作 vLLM 模型构造、调用 |
| `VllmModelForTextGeneration` | `compute_logits(hidden_states)` | 注册表 | 可以做生成 |
| `VllmModelForPooling` | `pooler` | 注册表 | 可以做 embedding、分类、打分 |
| `SupportsPP` | `make_empty_intermediate_tensors`；`forward` 在非末段返回 `IntermediateTensors` | 注册表检查；开了 PP 而模型不支持时，`ModelConfig` 抛 `NotImplementedError` | 允许按层切到多个 stage |
| `SupportsMultiModal` | `embed_multimodal`、`get_placeholder_str`，并登记处理器 | 注册表 | 跑 encoder，把图片 embedding 填进占位符 |
| `IsHybrid`、`HasInnerState`、`IsAttentionFree` | 声明即可；状态形状由各层自己给 | 注册表 | 按混合模型管理 KV |
| `SupportsLoRA` | `packed_modules_mapping`、`embedding_modules` | Worker 建好模型后，不支持就抛 `ValueError("… does not support LoRA yet.")` | 把线性层换成带 LoRA 的包装层 |
| `SupportsEagle3` | 在指定层输出中间 hidden states | Worker 建好模型后，不支持就抛 `RuntimeError` | 可以作为 EAGLE-3 的 target |
| `MixtureOfExperts` | `num_moe_layers`、`set_eplb_state` | Worker 建好模型后 | 开了 EPLB 时，统计专家负载并重排 |
| `SupportsQuant` | `hf_to_vllm_mapper`、`packed_modules_mapping` | 模型构造时自动执行 | 让量化配置里的原始层名对上 vLLM 的融合层 |

Table: 主要的能力协议

检查分两批：前几行在**主进程解析配置时**检查，错误在加载模型之前就暴露；后几行在 **Worker 建好模型之后**检查，因为要决定给实例包上什么。

> [!NOTE] Java 经验参照：标记接口，但按结构判断
>
> 「用一组小接口声明能力，不让所有实现继承一个大基类」和 Java 里的标记接口很像。有两处差别：一是很多协议按结构判断，类上有约定的方法和属性就算数，不一定要写继承，所以第三方模型可以零依赖地接进来，代价是漏写一个方法不会在编译期被发现；二是声明不等于启用，模型声明支持 LoRA，启动时还要加 `--enable-lora` 才会走那条路。

### 2. 装进权重

#### 2.1 加载的五步

Worker 的 ModelRunner 在 `load_model()`（`vllm/v1/worker/gpu/model_runner.py`）里按 `load_format` 取一个加载器，默认是 `DefaultModelLoader`（`vllm/model_executor/model_loader/default_loader.py`），然后调用基类的 `load_model`：

```python title="vllm/model_executor/model_loader/base_loader.py：BaseModelLoader.load_model（节选）"
with set_default_torch_dtype(model_config.dtype):
    with target_device:
        # !ref load-init +5
        model = self.create_model(
            vllm_config=vllm_config,
            model_config=model_config,
            prefix=prefix,
        )
    # !ref load-weights
    self.load_weights(model, model_config)
    # !ref load-online +1
    if _has_online_quant(model):
        finalize_layerwise_processing(model, model_config)
    # !ref load-post
    process_weights_after_loading(model, model_config, target_device)
# !ref load-eval
model = model.eval()
```

1. [建结构](#load-init)：`create_model` 解析出类，用 `model_class(vllm_config=…, prefix=…)` 实例化，参数直接建在目标设备上。设 `VLLM_LOG_MODEL_INSPECTION=1` 会打印建好的结构。
2. [装权重](#load-weights)：把 checkpoint 里的（名字，张量）逐个交给 `model.load_weights()`。非量化模型还会查漏：有参数没被 checkpoint 覆盖，就抛 `Following weights were not initialized from checkpoint: …`。
3. [在线量化收尾](#load-online)：边加载边量化时才有这一步。
4. [转成 kernel 要的格式](#load-post)：逐个模块调用量化方法的同名钩子，做重排、打包、预先算好 scale。
5. [切到推理模式](#load-eval)。

第 2 步最容易出错。checkpoint 是训练框架存的，vLLM 的参数为推理重新组织过，两边有三处对不上：

- 名字不同
- 几个张量要合成一个
- 每张卡只要其中一片

前两处靠改名规则，第三处靠切片。

#### 2.2 改名与合并：规则写在模型类上

```python title="vllm/model_executor/models/qwen3.py（节选）"
class Qwen3Model(nn.Module, EagleModelMixin):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            # weight_name: (param_name, shard_id)
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        }
    )
```

第一行的意思是：名字里有 `.q_proj` 的权重，改成 `.qkv_proj`，并贴上标签 `"q"`。标签叫 `shard_id`，说明它是融合参数里的哪一段。用 Transformers backend 时，同样的规则由 Fuser 自动生成。

`qkv_proj` 把三个投影合成一次矩阵乘，`gate_up_proj` 把 MLP 的两个投影合成一次，都是为了少提交几个 kernel。

#### 2.3 切片：每个 rank 只取自己的那几行

每张卡上的 `qkv_proj` 是一个 `QKVParallelLinear`（`vllm/model_executor/layers/linear.py`），由 q、k、v 三段拼成，每段取自对应权重里属于本 rank 的行。装一段要算三个数：

- **每段行数** = 每张卡分到的头数 × 每个头的维数
- **装到哪** = 前面几段的行数之和，由标签 `shard_id` 决定
- **从哪一行开始取** = rank × 每段行数

先看一个小例子：4 个 Q 头、2 个 KV 头、每个头 2 维，切给 2 张卡。

![权重切片：q_proj 的 8 行、k_proj 和 v_proj 的 4 行，各取一半装进两个 rank 的 qkv_proj](/img/in-post/model-shapes-weight-slices.svg)

**说明**：

- **每段行数**：每张卡 2 个 Q 头、1 个 KV 头，q 段是 2 × 2 = 4 行，k、v 段各是 1 × 2 = 2 行。
- **装到哪**：q 段从第 0 行开始，k 段从第 4 行，v 段从第 4 + 2 = 6 行。两张卡一样。
- **rank 1 取哪几行**：q 段从 1 × 4 = 4 开始，取第 4 到 7 行；k、v 段从 1 × 2 = 2 开始，取第 2、3 行。

#### 2.4 代入 Qwen3-8B

换成真实的 Qwen3-8B（hidden 4096，32 个 Q 头，8 个 KV 头，每个头 128 维，MLP 中间维度 12288），TP = 2：

| checkpoint 里的权重 | 形状 | → vLLM 参数 | `shard_id` |
|---|---|---|---|
| `self_attn.q_proj.weight` | [4096, 4096] | `self_attn.qkv_proj.weight` | `"q"` |
| `self_attn.k_proj.weight` | [1024, 4096] | `self_attn.qkv_proj.weight` | `"k"` |
| `self_attn.v_proj.weight` | [1024, 4096] | `self_attn.qkv_proj.weight` | `"v"` |
| `mlp.gate_proj.weight` | [12288, 4096] | `mlp.gate_up_proj.weight` | `0` |
| `mlp.up_proj.weight` | [12288, 4096] | `mlp.gate_up_proj.weight` | `1` |

Table: Qwen3-8B：checkpoint 权重到融合参数的映射（省去 `model.layers.N.` 前缀）

![Qwen3-8B、TP = 2：一个 rank 上 qkv_proj 与 gate_up_proj 的行布局](/img/in-post/model-shapes-fused-weight-layout.svg)

rank 1 的五段逐个算出来：

| 段 | 每段行数 | 装到哪 | 取原权重的哪几行 |
|---|---|---|---|
| q | 32 ÷ 2 × 128 = 2048 | 0 | 1 × 2048 起，第 2048～4095 行 |
| k | 8 ÷ 2 × 128 = 512 | 2048 | 1 × 512 起，第 512～1023 行 |
| v | 512 | 2048 + 512 = 2560 | 第 512～1023 行 |
| gate | 12288 ÷ 2 = 6144 | 0 | 1 × 6144 起，第 6144～12287 行 |
| up | 6144 | 6144 | 第 6144～12287 行 |

Table: Qwen3-8B、TP = 2：rank 1 的五段怎样装

> [!NOTE] 卡数比 KV 头多时怎样切
>
> 8 个 KV 头跑 TP = 16，一张卡分不到一个完整的 KV 头，于是每个头在两张卡上各存一份，`num_kv_head_replicas` = 2。k、v 段算起点时，用的不是 `tp_rank`，而是 `tp_rank // num_kv_head_replicas`：rank 0 和 rank 1 都得 0，取的是同一个头。q 段不受影响。

#### 2.5 谁来执行：AutoWeightsLoader

`Qwen3ForCausalLM.load_weights` 只有一句，把活交给 `AutoWeightsLoader`（`vllm/model_executor/models/utils.py`）。它先按映射改名、贴标签，再按名字逐级找到参数：

- 这一层不在本 PP stage（`PPMissingLayer`）：跳过
- 子模块自己有 `load_weights`：交给它，由融合层完成上面的偏移与切片
- 普通参数：调用参数上的 `weight_loader`，没有就整块拷贝
- 找不到对应的模块或参数：抛 `ValueError`，说明哪个名字对不上

权重装错不一定报错。名字和形状碰巧对得上时，程序照常运行，只是 logits 偏了，或者单卡正确、多卡不对。所以[第七章](#3-验收阶梯每级只加一个变量)的验收要和参考实现对数值，不能只看能不能生成文本。

## 四、运行时层：状态怎样声明、怎样传进来

模型在步与步之间要保留的数据叫**推理状态**。最常见的是 KV Cache，MLA 的 latent、Mamba 类层的定长状态也是。模型文件自己不分配、也不保存状态，它和运行时之间只有两处接触：启动时声明要什么，每一步由 attention 层取来用。

### 1. 状态怎样声明：每层给出自己的 KV 规格

#### 1.1 声明两件事：长什么样、归谁管

每个带状态的层实现一个方法 `get_kv_cache_config(vllm_config)`，返回一个 `KVCacheLayerConfig`（`vllm/v1/kv_cache_interface.py`）。它说清两件事：

- **`spec`**：一页长什么样，几个头、每个头几维、什么 dtype，据此算出一页多少字节。
- **`manager_config`**：用哪个 manager 管理，也就是什么时候分配、什么时候可以释放。

最普通的 attention 层：

```python title="vllm/model_executor/layers/attention/attention.py：Attention.get_kv_cache_config（节选）"
# !ref spec-attn +7
spec = AttentionSpec(
    block_size=block_size,
    num_kv_heads=self.num_kv_heads,
    head_size=self.head_size,
    head_size_v=self.head_size_v,
    dtype=self.kv_cache_torch_dtype,
    kv_quant_mode=quant_mode,
)
# !ref spec-mgr
return FullAttentionManager.layer_config(spec)
```

[形状](#spec-attn)和[管理方式](#spec-mgr)分开写，可以各自组合。

#### 1.2 四种层的规格

滑动窗口层的 `spec` 和普通 attention 一样，只换了 manager；MLA 反过来，manager 一样，只换了 `spec`。各种 manager 在 `vllm/v1/core/single_type_kv_cache_manager.py`：

| 层 | `spec` | manager | 一页放什么 |
|---|---|---|---|
| 普通 attention | `AttentionSpec` | `FullAttentionManager` | 一个 block 的 K 和 V，请求结束才释放 |
| 滑动窗口 | `AttentionSpec` | `SlidingWindowManager` | 同上，窗口外的 block 可以提前释放 |
| MLA | `MLAAttentionSpec` | `FullAttentionManager` | 一个 block 的 latent，不分 K、V |
| Mamba 类 | `MambaSpec` | `MambaManager` | 一份定长状态，大小与 token 数无关 |

Table: 几种状态的规格与管理方式

同一个请求在四种层里各占多少、哪些已经释放：

![四种层的一页放什么、什么时候释放](/img/in-post/model-shapes-registration-kv-specs-and-kernels-pages.svg)

滑动窗口层算位置 12 的 token 时，前面 0 到 11 已经算完，窗口是 6，只看得到位置 7 到 12。第 1 个 block 里是 token 0 到 3，全部用不到，可以释放；第 2 个 block 里还有 token 7，要留着。

#### 1.3 一页多少字节，能放多少 block

一层里一个 block 的字节数：

> `block_size` × KV 头数 × (K 的维数 + V 的维数) × 每个数的字节数

默认 `block_size` 是 64，bf16 每个数 2 字节：

| | Qwen3-8B | DeepSeek V3（MLA） |
|---|---|---|
| KV 头数 | 8 | 1 |
| K 的维数 + V 的维数 | 128 + 128 | 576 + 0 |
| 一层一个 block | 64 × 8 × 256 × 2 = 262,144 字节（256 KiB） | 64 × 1 × 576 × 2 = 73,728 字节（72 KiB） |

Table: 一层里一个 block 占多少显存

调度器再用它算能放多少 block。Qwen3-8B 有 36 层，一个 block 在每层各占一页，共 36 × 256 KiB = 9 MiB。假设单卡留给 KV Cache 的显存是 18 GiB，就能放 18 GiB ÷ 9 MiB = 2048 个 block，也就是 2048 × 64 = 131,072 个 token。

调度器按这份规格算 block 数，Worker 按同一份规格分配张量。新模型换了规格，两边的数一起变，模型文件里不用再写别的。

#### 1.4 声明之后：分组和分配由运行时完成

```mermaid
%% 图：KV 规格从模型层到调度器：层只声明，分组、算 block 数和分配都由运行时完成
flowchart TB
    A["<b>Worker：每个 attention 层</b><br/>get_kv_cache_config() 返回本层的规格"]
    B["<b>Worker：get_kv_cache_layer_configs</b><br/>• 收集「层名 → 规格」<br/>• 跳过共用别层 KV 的层、不缓存的层"]
    D["<b>EngineCore：分组</b><br/>• 规格相容的层放一组，共用 block table<br/>• 按页大小算出能放多少 block"]
    E["<b>Worker：GPU 显存</b><br/>按规格的形状分配 KV 张量"]
    K["<b>EngineCore：KVCacheManager</b><br/>每组用自己的 manager 分配、回收、查前缀"]
    A --> B
    B -- "启动时发给 EngineCore" --> D
    D -- "分配多少 block" --> E
    D -- "分成哪几组" --> K
    classDef w fill:#e8f5e9,stroke:#2e7d32;
    classDef c fill:#fff8e1,stroke:#f9a825;
    class A,B,E w;
    class D,K c;
```

Worker 收集规格的函数在 `vllm/v1/worker/gpu/attn_utils.py`。分组和多组之间怎样协调，见[《KV Cache》的混合 KV 一章](/kv-cache-memory-core.html#五混合-kv一个模型里有几种注意力)。新模型的状态如果能用现有的 `spec` 和 manager 表示，运行时一行都不用改；表示不了，就要新写规格或 manager，这是接入里最贵的情况。

### 2. 状态怎样传进来：forward context

#### 2.1 模型的 forward 里没有 KV Cache

`Qwen3Attention.forward` 的全部内容：

```python title="vllm/model_executor/models/qwen3.py：Qwen3Attention"
def forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    # !ref attn-qkv +1
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    # !ref attn-norm +4
    if self.qk_norm:
        q_by_head = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim))
        q = q_by_head.view(q.shape)
        k_by_head = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim))
        k = k_by_head.view(k.shape)
    # !ref attn-rope
    q, k = self.rotary_emb(positions, q, k)
    # !ref attn-call
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output
```

[一次投影再切开](#attn-qkv)，[给 q、k 按头做归一化](#attn-norm)（Qwen3 特有），[加上 RoPE](#attn-rope)，最后[把 q、k、v 交给 `self.attn`](#attn-call)。这里没有 block table，也没有每条序列的长度。

#### 2.2 另一条路：forward context

ModelRunner 每一步把这些信息放进 **forward context**（`vllm/forward_context.py`），attention 层要用时自己去取：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
%% 图：模型与运行时的接缝：forward 只收 input_ids 与 positions，attention 要的 metadata 与 KV Cache 从 forward context 取
flowchart TB
    SO["<b>SchedulerOutput</b><br/>本步每个请求推进几个 token"]
    MR["<b>GPUModelRunner</b><br/>• 拼 input_ids、positions<br/>• 构造 attn_metadata<br/>• set_forward_context 放入本步 metadata"]
    subgraph MODEL["模型文件 qwen3.py：只描述计算"]
        direction TB
        FWD["<b>Qwen3ForCausalLM.forward</b><br/>(input_ids, positions)"]
        ATT["<b>Qwen3Attention.forward</b><br/>• qkv_proj → split<br/>• q_norm、k_norm<br/>• rotary_emb(positions, q, k)<br/>• self.attn(q, k, v)"]
        FWD --> ATT
    end
    subgraph RT["公共 Attention 层与后端：替模型管状态"]
        direction TB
        AL["<b>Attention 层</b><br/>构造时 get_attn_backend 选定后端"]
        OP["<b>unified_attention_with_output</b><br/>• get_attention_context(layer_name)<br/>• 取出本层 attn_metadata 与 kv_cache"]
        IMPL["<b>后端 impl.forward</b><br/>FlashAttention / FlashInfer / Triton …"]
        AL --> OP --> IMPL
    end
    SO --> MR --> FWD
    ATT --> AL
    MR -. "forward context" .-> OP
```

**说明**：

- **forward context** 是一个全局的上下文对象，只在这一步 forward 期间有效。
- **`layer_name`** 是取数据的钥匙。每个 `Attention` 层构造时记下自己的名字，forward 时用名字取出本层的 KV 张量。
- **分工**：模型文件描述 attention 的语义（几个头、多宽、是否滑窗），公共 `Attention` 层负责读写 KV、调用 kernel。换调度策略、换 kernel，模型文件都不用改。

#### 2.3 例子：一步里两边各看到什么

`block_size` = 4，这一步有两个请求：

- **R1** 在 Decode：已经算过 6 个 token，这一步算位置 6，占 block 3 和 1。
- **R0** 在 Prefill：prompt 有 3 个 token，占 block 2。

| 数据 | 这一步的值 | 走哪条路 |
|---|---|---|
| `input_ids` | 4 个 token：R1 的 1 个，R0 的 3 个 | `forward` 的参数 |
| `positions` | [6, 0, 1, 2] | `forward` 的参数 |
| `seq_lens` | [7, 3] | forward context |
| `block_table` | R1：[3, 1]；R0：[2] | forward context |
| `slot_mapping` | [6, 8, 9, 10] | forward context |

Table: 一步里的数据走哪条路

![一步里的数据分两条路：模型收到 4 个 token 和 positions，attention 从 forward context 取 seq_lens、block_table、slot_mapping，再去 KV 池读写](/img/in-post/model-shapes-registration-kv-specs-and-kernels-forward-context.svg)

**说明**：

- **模型只看到一条 4 个 token 的序列**，不知道它们属于两个请求。RoPE 只要 `positions` 就能算。
- **attention 要分清两个请求**，靠的是 `seq_lens` 和 `block_table`：R1 的 q 读 block 3 和 1 里的 7 个位置，R0 的 q 只读 block 2 里的 3 个。
- **`slot_mapping` 是新 K、V 写到哪一格**（[《KV Cache》写入一节](/kv-cache-memory-core.html#2-写入prefill-批量写decode-逐-slot-追加)），等于 block 编号 × 4 + block 内偏移。R1 的位置 6 在第 2 个 block、偏移 2，写到 1 × 4 + 2 = 6；R0 写到 2 × 4 + 0、1、2，也就是 8、9、10。

ModelRunner 怎样把 `SchedulerOutput` 变成这些张量，见[《GPU 执行（上）》第二章](/gpu-execution-kernels-and-graphs.html#二forward-之前scheduleroutput-如何变成-gpu-张量)。

## 五、算子层：Attention 后端、CustomOp 与量化方法

到这一层，模型要算什么、状态放在哪都定了，剩下的是用哪个 kernel 来算。

### 1. 三个入口

| 入口 | 替换什么 | 谁来选 | 怎样扩展 |
|---|---|---|---|
| Attention 后端 | 整个 attention 的计算，包括读写 KV | `get_attn_backend`，层构造时选一次 | 实现 `AttentionBackend` |
| `CustomOp` | 一个算子：激活函数、归一化、RoPE 等 | 按平台和 `custom_ops` 配置，构造时选一次 | `@CustomOp.register`，树外用 `register_oot` |
| 量化方法 | 线性层的权重格式和乘法 | 量化配置按层名匹配 | `QuantizationConfig` + `LinearMethodBase` |

Table: 算子层的三个入口

#### 1.1 Attention 后端：整个 attention 换一份实现

`Attention.__init__` 把本层的条件交给 `get_attn_backend`：每个头多宽、什么 dtype、KV 用什么 dtype、是不是 MLA、有没有滑动窗口。它从当前平台的候选里选出第一个都支持的，之后不再变。各个后端用什么 kernel、怎样分块，见[《GPU 执行（上）》第五章](/gpu-execution-kernels-and-graphs.html#五减少-hbm-读写flashattention线性注意力层与算子融合)。

#### 1.2 CustomOp：一个算子换一份实现

一个 `CustomOp`（`vllm/model_executor/custom_op.py`）有一个名字和几份实现：`forward_native` 是纯 PyTorch 的参考实现，`forward_cuda`、`forward_hip`（ROCm）、`forward_xpu`、`forward_cpu` 等是各平台的手写 kernel。用哪一份在构造时决定：

```mermaid
%% 图：一个 CustomOp 用哪份实现：先看开关，再看平台
flowchart LR
    N["<b>CustomOp</b><br/>例如 silu_and_mul"] --> E{"custom_ops 里<br/>启用了它吗？"}
    E -->|"否"| P["<b>forward_native</b><br/>纯 PyTorch，编译器能把它<br/>和前后的算子融合"]
    E -->|"是"| T{"当前平台"}
    T -->|"CUDA"| C["forward_cuda"]
    T -->|"ROCm"| H["forward_hip"]
    T -->|"XPU / CPU / TPU"| X["forward_xpu / cpu / tpu"]
    T -->|"树外平台"| O["forward_oot"]
```

#### 1.3 默认用哪一份：看有没有编译器

开关是 `CompilationConfig.custom_ops`：先定一个基调 `"all"` 或 `"none"`，再用 `"+名字"`、`"-名字"` 单独调整。用户不写时，vLLM 按有没有编译器来定：

- **用 Inductor 编译（默认）**：基调是 `"none"`，用 PyTorch 实现，让编译器把相邻的算子融合成一个 kernel。
- **不编译（例如 `--enforce-eager`）**：基调是 `"all"`，没有编译器帮忙，手写 kernel 更快。

编译时为什么不用手写 kernel，见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#4-编译期融合开编译时由-pass-在图上换成融合-kernel)。

以 CUDA 上的 `SiluAndMul`（登记的名字是 `silu_and_mul`）为例：

| `custom_ops` | `SiluAndMul` 用哪份 |
|---|---|
| `["none"]` | `forward_native`：`F.silu(x[..., :d]) * x[..., d:]` |
| `["none", "+silu_and_mul"]` | `forward_cuda`：调用 `torch.ops._C.silu_and_mul` |
| `["all"]` | `forward_cuda` |
| `["all", "-silu_and_mul"]` | `forward_native` |

Table: 四种 custom_ops 写法下 SiluAndMul 的选择

个别算子 vLLM 会自己打开。例如权重按块量化的 FP8 模型会自动启用 `quant_fp8`，因为手写的量化 kernel 在 H100 上更快。

> [!NOTE] 比算子更大的替换：PluggableLayer
>
> `PluggableLayer` 把整层换掉，包括里面的参数和子模块。线性层、`LogitsProcessor`、MLA 层都是可插拔的，树外的硬件插件用 `register_oot` 登记自己的版本。没有这些入口的地方，外部代码只能用 monkey patch，也就是运行时直接改掉别人模块里的属性。它依赖内部细节，版本一变就可能失效，只适合临时验证。

#### 1.4 量化方法：线性层换一种权重格式

线性层自己不保存权重格式，而是把三件事交给 `LinearMethodBase` 的子类：

- `create_weights`：按量化格式建参数，例如 INT4 权重加一组 scale
- `process_weights_after_loading`：加载完转成 kernel 要的排列
- `apply`：前向时调用对应的 kernel

`QuantizationConfig` 读 checkpoint 里的量化配置，决定每一层用哪个方法。它按**层名**匹配，所以模型文件给每一层都要传对 `prefix`。

checkpoint 里写的是 `q_proj`、`k_proj`、`v_proj`，vLLM 里只有 `qkv_proj`，中间靠 `packed_modules_mapping` 对上。例如量化配置说「第 0 层的这三个投影不量化」，vLLM 建第 0 层的 `qkv_proj` 时：

1. 拿到 `prefix`：`model.layers.0.self_attn.qkv_proj`。
2. 按 `packed_modules_mapping` 拆回三个原始名字：`…self_attn.q_proj`、`…k_proj`、`…v_proj`。
3. 逐个查量化配置：三个都写着不量化，这一层就不量化。

三个里只有一部分不量化时，vLLM 抛 `ValueError`（`Detected some but not all shards of … are quantized`）：它们已经合成一个参数，只能用同一种格式。

各种量化格式怎样算，见[《GPU 执行（上）》第六章](/gpu-execution-kernels-and-graphs.html#六低精度让每个数更小)。

### 2. 编译的边界

`torch.compile` 要求图是固定的，服务时每一步的 token 数、KV 位置却都在变。vLLM 在两处划清边界。

#### 2.1 模型类上：哪些输入的哪一维会变

```python title="vllm/model_executor/models/qwen3.py（节选）"
@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class Qwen3Model(nn.Module, EagleModelMixin):
    ...
```

这个装饰器在 `vllm/compilation/decorators.py`。`"input_ids": 0` 的意思是第 0 维（这一步的 token 数）会变，其余都固定。`positions` 写 `-1`，因为 M-RoPE 的位置有三行，会变的是最后一维。

#### 2.2 编译配置里：在哪些算子处切图

`CompilationConfig._attention_ops`（`vllm/config/compilation.py`）列出要把图切开的算子，例如 `vllm::unified_attention_with_output`、`vllm::unified_mla_attention_with_output`、`vllm::mamba_mixer2`。它们依赖每步都变的 metadata，切出来单独执行；切点之间的部分整段编译、融合。

#### 2.3 新模型要做到的两点

想用上编译和 CUDA Graph：

1. `forward` 里不按张量的**值**走 Python 分支，否则编译器追踪不下去。
2. 新写的 attention 类算子要注册成自定义算子，并加进切图的列表。

切图和融合的细节见[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#5-切图的位置就是融合的边界)。

## 六、抽象的边界：仍需特化 kernel

### 1. 通用实现和特化实现怎样取舍

三层抽象保证新模型**能跑**，不保证**跑得最快**。抽象的好处是把部件切开、各自替换，代价也在这里：有些优化正好要跨过部件的边界。例如 MoE 层的最后一步是多卡求和，下一层的第一步是归一化，合成一个 kernel 更快，但它们分属两个模块，通用的写法里碰不到一起。

| | 通用实现 | 特化实现 |
|---|---|---|
| 接入速度 | 快 | 慢 |
| 适用范围 | 很多模型、很多平台 | 一个模型、一种硬件 |
| 性能 | 够用 | 最高 |
| 维护成本 | 低 | 高，每个平台一份 |

Table: 通用实现与特化实现的取舍

判断的依据是模型改了什么：

- **只改计算结构**，例如换激活函数、换归一化位置：通用抽象通常够用。
- **改了数据怎样存、怎样读，或者几张卡怎样配合**：往往要特化。比如把 MLA 的 latent 还原成完整的 K、V 再用普通 attention 去算，也能得到正确结果，但省下的显存和带宽全部还了回去。

### 2. 例子：Qwen3.5 按硬件各写一份

最看重性能的一批模型，在 v0.35.0 里有单独的目录 `vllm/models/`，每个模型按硬件分子目录。Qwen3.5 在 `vllm/models/qwen3_5/`，它的入口文件只做一件事：看当前是什么平台，导入对应的实现。

```mermaid
%% 图：Qwen3.5 按平台选择实现：入口相同，NVIDIA、AMD、Intel XPU 各有一份，其他平台回到通用实现
flowchart LR
    R["<b>注册表</b><br/>Qwen3_5ForConditionalGeneration<br/>→ vllm.models.qwen3_5"] --> I{"<b>__init__.py</b><br/>current_platform"}
    I -->|"CUDA"| N["<b>nvidia/model.py</b><br/>• 不走 torch.compile<br/>• 手写融合 kernel + CUDA Graph"]
    I -->|"ROCm"| A["<b>amd/model.py</b><br/>同样的思路，用 AMD 的 kernel"]
    I -->|"XPU"| X["<b>xpu/model.py</b><br/>用 XPU 的图捕获"]
    I -->|"其他"| G["<b>通用实现 qwen3_5.py</b><br/>• 在 vllm/model_executor/models/ 下<br/>• 走 torch.compile"]
    classDef s fill:#ffebee,stroke:#c62828;
    classDef g fill:#e8f5e9,stroke:#2e7d32;
    class N,A,X s;
    class G g;
```

**说明**：

- **特化在哪**：NVIDIA 版直接在模型代码里调用融合 kernel，例如把多卡求和与 RMSNorm 合成一步的 `fused_allreduce_gemma_rms_norm`。通用版里这两步由不同的模块完成，要靠编译器事后去融合。
- **代价**：NVIDIA 版的 `model.py` 有 1107 行，通用版是 764 行，而且 AMD、XPU 各要再写一份。
- **不变的部分**：注册表、KV 规格、forward context 都和普通模型一样。特化的是一个模型的 `forward`，没有扩散到调度器。

DeepSeek V4、Kimi K3、MiniMax M3 等也在这个目录里。大多数模型不需要走到这一步。

## 七、接入一个新模型的完整路径

> **一个新模型，应该按什么顺序分析、实现、验证和优化？[^q4]**

原则是**先有一个正确的最小实现，再逐个加上并行、量化、编译和特化 kernel**。几样一起改，出了错不知道是谁的问题。

### 1. 先试一试，再决定写什么

官方接入文档的第一条就是：先看 `vllm serve <model>` 能不能直接跑。结果对应三种决策：

```mermaid
%% 图：三种接入决策：先试 Transformers backend，不行再写模型文件，状态或 attention 表示不了才扩展运行时
flowchart TB
    S["<b>vllm serve &lt;model&gt;</b>"] --> Q1{"能跑，输出正确，<br/>速度也够？"}
    Q1 -->|"是"| A["<b>A. 直接复用</b><br/>• 走 Transformers backend 或已有实现<br/>• 不写代码"]
    Q1 -->|"否"| Q2{"公共层能拼出它的计算，<br/>现有 KV 规格能表示它的状态？"}
    Q2 -->|"能"| B["<b>B. 写一个模型文件</b><br/>• 组合公共层，或继承相近的模型<br/>• 登记到注册表，补权重映射"]
    Q2 -->|"不能"| C["<b>C. 扩展运行时或算子</b><br/>• 新的 KV 规格或 manager<br/>• 新的 Attention 后端、能力协议"]
    classDef a fill:#e8f5e9,stroke:#2e7d32;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#ffebee,stroke:#c62828;
    class A a;
    class B b;
    class C c;
```

决定走 B 或 C 之前，先列一张差异表，逐项和最相近的已有模型比：

| 检查项 | 要弄清的问题 | 不同时改哪里 |
|---|---|---|
| Attention | GQA、MLA、滑窗，还是新的形式 | 模型层；新形式要加算子层 |
| 状态 | 是 K、V，还是压缩的或定长的 | 运行时层的 KV 规格 |
| MLP | Dense 还是 MoE，路由规则是什么 | 模型层、并行配置 |
| 位置编码 | 普通 RoPE、M-RoPE，还是特殊缩放 | 模型层；positions 的形状变了还要看 ModelRunner |
| 输入 | 有没有图片、音频 | 多模态处理器 |
| 输出 | 有没有 MTP 等额外的头 | draft 模型类、投机解码 |
| 权重 | 名字、合并方式、量化格式 | 权重映射、量化配置 |

Table: 模型差异表的检查项

写之前还要定下**首次接入支持哪些功能**。PP、LoRA、投机解码可以留到后面，没有声明的能力引擎会直接拒绝，比带着没验证过的实现上线安全。

### 2. 写模型文件

一个生成模型的顶层类要提供这些成员（以 `Qwen3ForCausalLM` 为参照）：

| 成员 | 作用 | 何时需要 |
|---|---|---|
| `__init__(self, *, vllm_config, prefix="")` | 读配置，用公共层搭出结构；`prefix` 供量化、LoRA 按名字找到层 | 总是 |
| `embed_input_ids(input_ids)` | token id 变成 embedding；单独拿出来，便于多模态填入图片 embedding | 总是 |
| `forward(input_ids, positions, intermediate_tensors=None, inputs_embeds=None)` | 一次计算，返回最后一层的 hidden states；非末段 PP 返回 `IntermediateTensors` | 总是，前两个参数名不能改 |
| `compute_logits(hidden_states)` | 算出 logits | 生成模型；pooling 模型换成 `pooler` |
| `load_weights(weights)` | 返回已加载的参数名，用来查漏；通常只调用 `AutoWeightsLoader` | 总是 |
| `hf_to_vllm_mapper` | 权重改名与合并规则 | 名字或布局和 checkpoint 不同时 |
| `packed_modules_mapping` | 融合层由哪几个原始层组成 | 用了融合层，且要支持 LoRA 或量化 |
| `embedding_modules` | 标出 embedding 和 LM head | 支持 LoRA 时 |
| `make_empty_intermediate_tensors` | PP 各段之间传哪些张量 | 支持 PP 时 |
| `@support_torch_compile` | 哪些输入维度会变 | 要用 `torch.compile` 时，写在内层的 `XxxModel` 上 |
| 注册项 | 在 `registry.py` 加一行；树外用 `ModelRegistry.register_model` | 总是 |

Table: 生成模型的顶层类要提供的成员

表里没有调度、KV Cache、kernel，它们都在公共的 `Attention`、`*ParallelLinear` 层里。

结构和权重要**分开验证**。结构先用随机权重（`--load-format dummy`）跑通，再装真实权重。权重由内向外查：名字是否全部匹配 → 形状 → 单层输出 → hidden states → logits → 生成的文本。只比较最终文本不可靠，采样会掩盖中间的误差。

### 3. 验收阶梯：每级只加一个变量

vLLM 仓库里有一套现成的测试，可以照着一级级往上走[^q5]：

| 级 | 打开什么 | 用什么测 | 失败时先查 |
|---:|---|---|---|
| 1 | 注册与能力位 | 在 `tests/models/registry.py` 加一条 `_HfExamplesInfo`，跑 `test_registry.py` | 注册项、能力协议 |
| 2 | 建结构、初始化 KV | `test_initialization.py`：随机权重，层数压到最少 | 模型类、KV 规格 |
| 3 | 真实权重，单卡单请求 | 漏加载检查，单层输出与 Transformers 对比 | 权重映射 |
| 4 | 与参考实现对数值 | `tests/models/language/generation/test_common.py`：两边各贪心生成 32 个 token，取前 5 个 logprob，在第一个分叉处，双方选的 token 要在对方的前 5 名里 | 位置编码、mask、KV 读写 |
| 5 | 动态 batch、分段 Prefill | 同一条序列一次算完，与分成几段算完，logits 对比；再混入长短不同的请求 | 位置、KV 读写 |
| 6 | 长时间服务 | 流式、中途取消、抢占、反复加载，看有没有泄漏 | KV 回收、请求状态 |
| 7 | 多卡：TP → PP → EP | 每加一种，都和单卡对比 | 权重切分、段间传递 |
| 8 | 量化 | 先有未量化的基线，再比误差和收益 | 权重格式、scale、层名匹配 |
| 9 | 前缀缓存、投机解码 | 命中与未命中；候选接受 0 个、部分、全部 | 状态回退 |
| 10 | 编译、CUDA Graph、特化 kernel | 替换后重跑第 4 到 9 级 | 动态形状、融合 pass |

Table: 新模型的验收阶梯

**说明**：

- **第 5 级最容易漏，也最常出问题**。单请求、一次 Prefill 时一切正常，拆成几段就不对，几乎都是位置或 KV 写错了格子。
- **第 9 级的功能会改运行时状态**，首次上线不是必须的话，先不声明支持。

### 4. 性能分析与特化

数值正确之后再谈性能。先固定模型、硬件、输入输出长度和并发，建立基线，再用 profiling 找瓶颈。瓶颈不一定在 attention：小 batch 的 Decode 常常卡在提交 kernel、采样或通信上。指标怎样看、怎样从症状找到原因，见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)和[《线上调优》](/tuning-from-symptoms-to-parameters.html)。

只有 profiling 指向某个算子时，才写特化 kernel。每次替换后，回到第 4 级重新对数值。

### 5. 发布门槛

「类已经注册」或者「能生成一段通顺的文本」都不算接入完成。上线前至少满足：

1. 权重全部装配，没有漏加载
2. 单卡的 Prefill、Decode 与参考实现对得上
3. 长时间运行后，KV 和显存没有泄漏
4. 目标的并行与量化配置下，输出正确
5. 性能达到预期，瓶颈说得清楚
6. 没有验证过的能力没有声明

### 6. 接不上时先查哪一层

> **新模型接入失败时，先看哪一层？[^q6]**

| 现象 | 先查 | 典型线索 |
|---|---|---|
| 架构不支持 | 注册表 | 报错会说明是没登记、已移除，还是要装插件 |
| 生成、pooling 判断错 | `ModelConfig`、能力协议 | 启动参数 `--runner` 报不支持 |
| 开 PP、LoRA、EAGLE-3 被拒 | 能力协议 | `Pipeline parallelism is not supported for this model`、`does not support LoRA yet` |
| 权重名字对不上 | `hf_to_vllm_mapper` | `There is no module or parameter named …` |
| 有参数没加载 | `load_weights` | `Following weights were not initialized from checkpoint` |
| 不报错，但单卡 logits 就偏 | 结构、RoPE 参数、权重合并顺序 | `VLLM_LOG_MODEL_INSPECTION=1` 打印结构对照 |
| 单卡正确、多卡不对 | 权重切分、并行层 | 比较各 rank 取的行 |
| 一次 Prefill 正确，分段或混合 batch 不对 | KV 规格、位置、attention metadata | 验收阶梯第 5 级 |
| 某个后端才错 | Attention 后端、kernel | 用 `--attention-backend` 换一个后端对比 |
| 只有开编译才错 | 编译边界 | 加 `--enforce-eager` 对比 |
| 工具调用、思考过程解析不对 | Frontend 的 parser、chat template | 模型本身没有问题 |

Table: 按现象定位到层

顺序是：先确认模型被认出来，再确认能力声明，再确认权重，再看运行时状态，最后看后端、编译和性能。模型还没装对就去查 kernel，多半白费力气。

## 八、DeepSeek V3 和 V4 落在哪几层

> **DeepSeek V3 的 MLA、MoE、MTP 分别落在哪几层，vLLM 用什么接住它们？到了 V4 又改了什么？[^q7]**

DeepSeek V3 同时改了三处：缓存的内容（MLA）、MLP 的执行方式（MoE）、一步产出几个 token（MTP）。`DeepseekV3ForCausalLM` 是 `DeepseekV2ForCausalLM` 的空子类，代码都在 `deepseek_v2.py`。

### 1. MLA：缓存里存的东西变了

#### 1.1 每个 token 少存多少

普通 attention 为每个 token 缓存完整的 K 和 V。MLA 只缓存一个压缩后的向量（latent），用的时候再还原：

![普通 MHA 的 KV Cache 和 MLA 的 latent cache：高度都是 sequence_length，宽度按比例画，一个 token 是 65,536 字节对 1,152 字节](/img/in-post/model-shapes-kv-vs-latent.svg)

DeepSeek V3 有 128 个头，每个头 128 维。每层每个 token 用 bf16 存：

- **MLA**：512 维 latent + 64 维带位置信息的 key = 576 维，576 × 2 = 1,152 字节
- **完整的 K 和 V**：128 × (128 + 128) × 2 = 65,536 字节

1,152 ÷ 65,536 ≈ 1.8%。这里拿来比较的是每头 128 维、不压缩的普通 MHA。推导见[《Attention 变体与 KV cache》的 MLA 一章](/attention-variants-and-kv-cache.html#四mla把-kv-压成一个-latent)。

#### 1.2 模型层：一个 MLA 层

`DeepseekV2MLAAttention`（`vllm/model_executor/models/deepseek_v2.py`）准备好各个投影，交给公共的 `MultiHeadLatentAttentionWrapper`（`vllm/model_executor/layers/mla.py`）。这是一个 `PluggableLayer`，硬件插件可以整层替换。

#### 1.3 运行时层：一种新的规格

层自己声明缓存长什么样：

```python title="vllm/model_executor/layers/attention/mla_attention.py：MLAAttention.get_kv_cache_config（节选）"
common_kwargs = dict(
    block_size=vllm_config.cache_config.block_size,
    # !ref mla-heads
    num_kv_heads=1,
    # !ref mla-tp
    max_tp_shards=1,
    # !ref mla-head-size
    head_size=self.head_size,
    dtype=kv_cache_dtype,
    ...
)
spec = MLAAttentionSpec(**common_kwargs, ...)
# !ref mla-mgr
return FullAttentionManager.layer_config(spec)
```

- [只有一个「头」](#mla-heads)，[宽度是 576](#mla-head-size)。`MLAAttentionSpec` 把 V 的宽度固定为 0，一页的字节数就只算一份。
- [不随 TP 切分](#mla-tp)：latent 是所有头共用的，每张卡都要存完整的一份。
- [管理方式和普通 attention 一样](#mla-mgr)：分配、回收、前缀缓存都按 block 进行。前缀命中时共享整个 block，里面存什么格式不影响，不需要转换。

需要关心格式的是跨实例搬 KV：PD 分离时，MLA 的 latent 每个 TP rank 都有完整的一份，不用像 GQA 那样按头切开再拼（[《PD 分离》](/prefill-decode-disaggregation.html)）。

#### 1.4 算子层：一组 MLA 后端

`vllm/v1/attention/backends/mla/` 下有 FlashMLA、FlashInfer MLA、CUTLASS MLA、Triton MLA 等。它们把 Prefill 和 Decode 分开算：

- **Prefill**：把 latent 还原成完整的 K、V，再按普通 attention 算。
- **Decode**：把还原用的矩阵先乘进 query，直接在 latent 上算，不用还原。这叫矩阵吸收。

Prefill 为什么不也这样做？因为两个阶段卡在不同的地方：

- **Decode 卡在读显存**。一个请求一次只有 1 个 query，吸收以后，每个历史 token 只读 576 个数。多出来的计算不是瓶颈。
- **Prefill 卡在算力**。几千个 query 一起算，吸收会让每个头对每个历史 token 的计算从 320 维（K 192 维 + V 128 维）变成 1088 维（576 + 512），约 3.4 倍。还原 K、V 每个 token 只做一次，反而更省。

推导见[《Attention 变体与 KV cache》的算量一节](/attention-variants-and-kv-cache.html#6-吸收后的算量与访存decode-划算prefill-不一定)。

### 2. MoE：每个 token 走不同的专家

MoE 把一个大 MLP 换成很多小 MLP（专家），路由器为每个 token 选几个。DeepSeek V3 有 256 个路由专家，每个 token 选 8 个，另有 1 个所有 token 都走的共享专家。专家在多卡上怎样分布、token 怎样发过去再收回来，见[《Multi-GPU》的 EP 一章](/multi-gpu-scaling-strategies.html#五ep-expert-parallelism把-expert-分到各张卡)。

- **模型层**：`DeepseekV2MoE` 由三部分组成：路由器 `GateLinear`、共享专家 `DeepseekV2MLP`、用 `FusedMoEFactory` 建的路由专家。所有专家的权重放在一个融合层里。checkpoint 里每个专家的权重各存一份，加载时按专家编号写进融合参数的对应位置。
- **运行时层**：`SchedulerOutput` 里没有任何 MoE 字段。每个 token 走哪几个专家，要等 forward 算到这一层才知道，调度器没法提前安排。运行时要做的是启动时把专家分到各张卡（EP）。如果某些专家特别忙，由 EPLB 统计负载、调整专家的摆放，模型只要实现 `MixtureOfExperts` 协议。
- **算子层**：fused MoE kernel 一次算完这张卡上的所有专家；跨卡的 dispatch 和 combine 也封装在这一层里。

验证时除了数值，还要看多卡与单卡是否一致、token 收回来以后顺序对不对、负载是否严重倾斜。

### 3. MTP：同一个 checkpoint 建出第二个模型

DeepSeek V3 的 checkpoint 里多带了一层，训练时就用来预测再下一个 token。用它当投机解码的 draft，不需要另外找小模型。投机解码的原理（draft 猜几个，target 一次验证）见[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)，这里只看怎样接进来。

#### 3.1 模型层：改写架构名，再查一次注册表

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：DeepSeek MTP 的接入：同一个 checkpoint 经 hf_config_override 改写架构名，注册表解析出第二个模型类作为 draft
flowchart TB
    CK["<b>DeepSeek V3 checkpoint</b><br/>• architectures = DeepseekV3ForCausalLM<br/>• num_nextn_predict_layers = 1"]
    T["<b>Target 模型</b><br/>DeepseekV3ForCausalLM"]
    OV["<b>SpeculativeConfig.hf_config_override</b><br/>• architectures → DeepSeekMTPModel<br/>• n_predict = num_nextn_predict_layers"]
    R["<b>ModelRegistry</b><br/>DeepSeekMTPModel → deepseek_mtp.DeepSeekMTP"]
    D["<b>Draft 模型 DeepSeekMTP</b><br/>只有 MTP 那一层"]
    P["<b>MTPSpeculator</b><br/>连续跑 K 次 draft，得到 K 个候选"]
    CK --> T
    CK --> OV --> R --> D
    T -->|"最后一层 hidden states"| P
    D --> P
```

#### 3.2 一次 draft 算什么

输入有两个：刚生成的 token，和上一次计算的 hidden states。

```python title="vllm/model_executor/models/deepseek_mtp.py：DeepSeekMultiTokenPredictorLayer.forward（节选）"
# !ref mtp-mask
inputs_embeds = torch.where(positions.unsqueeze(-1) == 0, 0, inputs_embeds)
inputs_embeds = self.enorm(inputs_embeds)
previous_hidden_states = self.hnorm(previous_hidden_states)
# !ref mtp-concat +2
hidden_states = self.eh_proj(
    torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
)
# !ref mtp-block +4
hidden_states, residual = self.mtp_block(
    positions=positions,
    hidden_states=hidden_states,
    residual=None,
)
hidden_states = residual + hidden_states
return hidden_states, self.shared_head(hidden_states)
```

- token 先变成 embedding，和 hidden states [拼起来，再投影回原来的宽度](#mtp-concat)。
- 然后过[一个完整的 decoder 层](#mtp-block)，里面同样有 MLA 和 MoE，所以前两节的适配在这里直接复用。
- [位置 0 没有前一个 token](#mtp-mask)，embedding 置零。
- 返回两份 hidden states：前一份用来算 logits，得到这次猜的 token；后一份多过了一次归一化，留给下一次 draft 当输入。

#### 3.3 例子：一层 MTP 猜 3 个 token

要猜的个数 K 大于 MTP 的层数时，同一层循环使用。DeepSeek V3 只有 1 层 MTP，K = 3 就连跑 3 次：

![DeepSeek V3 的 MTP 层连猜 3 个 token](/img/in-post/model-shapes-registration-kv-specs-and-kernels-mtp-steps.svg)

**说明**：

- **蓝色的 t 是 target 算出的 token**，橙色的 d 是猜的，紫色的 h 是 hidden states，数字是位置。
- **第 1 次 draft** 用 target 刚采样的 t7，和 target 最后一层在位置 6 的 h6，猜出 d8。
- **后两次**用上一次自己的输出，所以越往后越容易猜错。
- **下一步**把 t7 和三个候选一起交给 target，一次 forward 验证。

#### 3.4 运行时层和算子层：复用投机解码的机制

**运行时层先占位置，再按接受数回退。** draft token 要占 token 预算，KV 要预留位置；验证后只前进被接受的个数，被拒的位置下一步直接覆盖，见[《GPU 执行（下）》的调度器与 KV 一节](/gpu-execution-speculative-decoding.html#六kv-cachelookahead-与回退)。

**算子层**的验证用公共的 `RejectionSampler`。

这两处由所有投机解码方法共用，不是为 MTP 单独写的。

### 4. 三个特性对照

| 特性 | 模型层 | 运行时层 | 算子层 | 重点验证 |
|---|---|---|---|---|
| MLA | `DeepseekV2MLAAttention` | 新规格 `MLAAttentionSpec`，管理方式不变 | 一组 MLA 后端 | 分段 Prefill 与一次算完是否一致 |
| MoE | `DeepseekV2MoE`、专家权重映射 | EP 分组、EPLB；调度器不变 | fused MoE kernel、跨卡通信 | 多卡与单卡是否一致 |
| MTP | `DeepSeekMTP`，由改写的架构名查到 | 复用投机解码的预算、槽位、回退 | 复用 `RejectionSampler` | 候选接受 0 个、部分、全部；贪心解码下开关 MTP 的输出一致 |

Table: DeepSeek 的三个特性落在哪几层

三个特性都穿过了三层，但真正**新增**的东西不多：MLA 加了一种规格和一组后端，MoE 加了融合专家层，MTP 只加了一个模型类。其余都是现成的扩展点。

### 5. DeepSeek V4：同样三层，又改了什么

V4 仍有 MoE 和 MTP，attention 换成了新的结构。原理见[《Attention 变体与 KV cache》的 DeepSeek-V4 一章](/attention-variants-and-kv-cache.html#五沿序列方向压缩deepseek-v4-的-csa-与-hca)，这里要用到三点：

- **几个 token 合存一格**。CSA 层每 4 个 token 合成一格，HCA 层每 128 个合成一格。远处的内容只留压缩后的格子。
- **每一层都另留最近 128 个 token 的原样 KV**，叫滑窗 KV。
- **所有头共用一个 512 维的向量**，K 和 V 都是它，用的时候不用再还原。

以 V4-Flash 为例，43 层里有 2 层只有滑窗，21 层是 CSA，20 层是 HCA。下面逐层看 vLLM 怎样接住它。

#### 5.1 运行时层：一个新字段，几种缓存并存

V3 每层只声明一种缓存，V4 每层要声明好几种：

| 缓存 | 哪些层有 | 一格代表几个 token | 一格多大 | manager |
|---|---|---|---|---|
| 滑窗 KV | 43 层都有 | 1 | 584 字节 | `SlidingWindowManager`，窗口 128 |
| 压缩 KV | CSA、HCA | 4 或 128 | 584 字节 | `FullAttentionManager` |
| 索引器的 K，用来挑选该读哪些格 | CSA | 4 | 132 字节 | `FullAttentionManager` |
| 压缩器的中间状态，等凑满一组再合成 | CSA、HCA | 1 | 2 到 8 KiB | `SlidingWindowManager`，窗口 8 或 128 |

Table: DeepSeek V4 每层要声明的几种缓存（FP8，英伟达 H100 默认的后端）

规格上新增的是 `tokens_per_state`，也就是一格代表几个 token：

```python title="vllm/models/deepseek_v4/attention.py：DeepseekV4Attention.get_kv_cache_config（节选）"
spec = MLAAttentionSpec(
    block_size=vllm_config.cache_config.block_size,
    num_kv_heads=1,
    max_tp_shards=1,
    head_size=self.head_dim,
    # !ref v4-ratio
    tokens_per_state=self.compress_ratio,
    ...
)
# !ref v4-mgr
return FullAttentionManager.layer_config(spec)
```

[一格代表 4 或 128 个 token](#v4-ratio)，所以同样 256 个 token 的 block，CSA 层装 64 格，HCA 层只装 2 格。[管理方式不用改](#v4-mgr)：调度器照旧按 token 数分 block，不知道里面压缩过。

变的是写到哪一格。token 是一组里的最后一个，才写一格；其他 token 只更新中间状态：

![DeepSeek V4 的几种缓存怎样写：位置 1019 在滑窗里写一格，在 CSA 层凑满一组写第 254 格，在 HCA 层不写](/img/in-post/model-shapes-registration-kv-specs-and-kernels-v4-slots.svg)

**说明**：

- **CSA 层最多选 512 格**（V4-Flash 的 `index_topk`）。图中只有 255 格，不够 512，所以全选。上下文有 100 万个 token 时，要从 26 万格里选。
- **block 大小是 256**。V4 的 kernel 只支持这个大小，没有指定 `--block-size` 时，启动时会从默认的 64 改成 256。
- **前缀命中按 256 个 token 对齐**。几种缓存的 block 大小不同（256、64、8、4），命中的长度要对每一种都是整数个 block，所以取最小公倍数。两个请求的公共前缀有 1000 个 token，最多命中 768 个。

随上下文增长的只有压缩 KV 和索引器的 K，平均到每个 token：

- **CSA 层**：（584 + 132）÷ 4 = 179 字节，21 层共 3,759 字节
- **HCA 层**：584 ÷ 128 ≈ 4.6 字节，20 层共约 91 字节

合计约 3,850 字节。V3 是 61 层 × 1,152 = 70,272 字节，V4-Flash 约是它的 5.5%。滑窗 KV 和中间状态每个请求有上限，没有算在里面。

> [!NOTE] 为什么比论文算出的 3,471 字节多
>
> 《Attention 变体与 KV cache》按模型的定义算，每个 token 是 3,471 字节。vLLM 多出两处：压缩 KV 每格多 8 字节的缩放因子（576 变成 584）；索引器的 K 默认用 FP8 存，每格 132 字节，不是 FP4 的 68 字节。后一处可以用 `--attention-config.indexer_kv_dtype mxfp4` 改成 FP4。

#### 5.2 模型层：按硬件分目录，专家按 token id 查表

- **代码位置变了**。V3 所有平台共用 `deepseek_v2.py`，V4 在 `vllm/models/deepseek_v4/` 下，英伟达、AMD、Intel XPU、CPU 各有一份 `model.py`，公共部分放在外层和 `common/`。入口 `__init__.py` 按当前平台选一份，做法和[第六章的 Qwen3.5](#2-例子qwen35-按硬件各写一份)相同。
- **前 3 层的 MoE 不用路由器**。每个 token 走哪 6 个专家，按 token id 查一张固定的表（`tid2eid`）。所以 `input_ids` 要一直传到 MoE 层，V3 里它在 embedding 之后就不用了。
- **残差有 4 路**（mHC）。层与层之间传的是 4 份 hidden states，每层先合成一份再算，算完再分回 4 份。
- **MTP 也有自己的类** `DeepSeekV4MTP`，接入方法和 V3 相同：改写架构名，再查一次注册表。V4 另外支持 DSpark，也是投机解码的一种 draft。

#### 5.3 算子层：模型自己选后端

V3 的 MLA 层经 `get_attn_backend` 选后端。V4 一次要读两种缓存，通用的后端接不住，所以由模型文件自己选：`_select_dsv4_attn_cls` 在 H100、B200 上默认用 FlashMLA，在 SM12 的卡上用 FlashInfer。新增的 kernel 有三类：

- **压缩**：把一组 token 的中间状态合成一格，同时做归一化、加 RoPE、量化、写入缓存。
- **挑选**：CSA 层的索引器给所有格子打分，选出 top-k。
- **稀疏 attention**：只读选中的压缩格和滑窗里的格。Decode 时直接从两种缓存里读；Prefill 先把它们取出来，拼进一块临时显存再算。

#### 5.4 和 V3 对照

| | V3 | V4 |
|---|---|---|
| 模型层 | 一份代码，各平台共用 | 按硬件分目录，各写一份 |
| 运行时层 | 新规格 `MLAAttentionSpec` | 沿用它，加 `tokens_per_state`；一层声明几种缓存 |
| 算子层 | 一组通用的 MLA 后端 | 专用后端，加压缩、挑选两类 kernel |
| Scheduler | 不改 | 不改 |

Table: DeepSeek V3 和 V4 各层的改动

V4 改得比 V3 深，但仍然停在三层里面：状态再复杂，也是用规格和 manager 说清楚的，所以 Scheduler 不用认识 CSA 和 HCA。

## 九、本文小结

| 层 | 接住的差异 | 关键对象 | 接入时做什么 |
|---|---|---|---|
| 模型层 | 算什么：结构、权重 | `ModelConfig`、注册表、能力协议、`WeightsMapper` | 先试 Transformers backend；不行就写一个模型文件 |
| 运行时层 | 状态长什么样 | `KVCacheLayerConfig`（规格 + manager）、forward context | 能用现有规格就不动；不能才加新的规格或 manager |
| 算子层 | 怎么算 | Attention 后端、`CustomOp`、`QuantizationConfig` | 每个硬件平台一份 kernel |

Table: 三层各接住什么差异

记住四点：

1. **让差异停在最上面的那一层**。能靠改名解决的不写模型文件，能用现有 KV 规格的不碰调度器。
2. **运行时层最贵**，因为调度器和 Worker 要按同一份规格一起变。
3. **模型文件只描述计算**。KV、block table、序列长度从 forward context 取，换调度、换 kernel 都不用改它。
4. **能跑和跑得快是两件事**。先用通用实现做对，再由 profiling 决定要不要按硬件特化。

## 十、自测

1. 一个新模型的结构和 Llama 相同，已经收进 Transformers 库，但 vLLM 的注册表里没有它的名字。`vllm serve` 会怎样？

   <details markdown="1"><summary>答案</summary>

   `model_impl` 默认是 auto，架构名不在表里时，vLLM 会尝试 Transformers backend。模型代码兼容（通过 Transformers 的 attention 接口调用、每层有 `layer_idx`）就能直接跑：词表 embedding、q/k/v、gate/up、RMSNorm 被换成 vLLM 的模块，attention 换成 vLLM 的 `Attention` 层。不需要写模型文件。

   </details>

2. `QKVFuser` 怎样在一个没见过的模型里认出 q、k、v？GQA 模型里怎样分清哪个是 q？

   <details markdown="1"><summary>答案</summary>

   它不看名字，看计算图：用 `torch.fx` 记录 `forward`，找到同一个输入恰好进了三个 Linear 的地方。三个输出宽度不同时，更宽的那个是 q，另外两个宽度相同的是 k、v。找到后建一个 `QKVParallelLinear`，把三次调用改写成一次调用加切分，并生成对应的权重映射规则。

   </details>

3. 32 个 Q 头、8 个 KV 头、每个头 128 维，TP = 4。rank 3 的 `qkv_proj` 有多少行？k 段从第几行开始，取 `k_proj` 的哪几行？

   <details markdown="1"><summary>答案</summary>

   每个 rank 有 8 个 Q 头、2 个 KV 头，三段分别是 1024、256、256 行，共 1536 行。k 段从第 1024 行开始。卡数没有超过 KV 头数，`num_kv_head_replicas` = 1，`shard_rank` = 3，取 `k_proj` 的第 768 到 1023 行。

   </details>

4. DeepSeek V3 的 MLA 为什么不能只在模型层适配？

   <details markdown="1"><summary>答案</summary>

   缓存的内容变了：不是 K、V 两份，而是一个 576 维的向量。一页的字节数变了，Worker 分配张量、调度器算能放多少 block 都要跟着变，所以要有新的 `MLAAttentionSpec`；读缓存的方式也变了，所以要有专门的 MLA 后端。分配和回收仍然按 block 进行，`FullAttentionManager` 可以照用。

   </details>

5. 滑动窗口层和普通 attention 层的 `spec` 都是 `AttentionSpec`，区别写在哪里？

   <details markdown="1"><summary>答案</summary>

   写在 manager 上。`spec` 只说一页长什么样，`manager_config` 说怎样管理：滑窗层用 `SlidingWindowManager`，窗口之外的 block 可以提前释放；普通层用 `FullAttentionManager`，请求结束才释放。

   </details>

6. 模型没有声明 `SupportsPP`，用户却加了 `--pipeline-parallel-size 2`。什么时候报错？为什么不用等到加载权重？

   <details markdown="1"><summary>答案</summary>

   主进程解析配置时就报错。注册表在子进程里检查模型类，把「不支持 PP」写进 `_ModelInfo`；`ModelConfig` 发现 PP 大于 1 而模型不支持，抛 `NotImplementedError("Pipeline parallelism is not supported for this model. …")`。这时 Worker 还没有开始建模型。

   </details>

7. 默认启动时，`CustomOp` 为什么反而不用手写的 CUDA kernel？加上 `--enforce-eager` 呢？

   <details markdown="1"><summary>答案</summary>

   默认用 Inductor 编译，`custom_ops` 的基调是 `"none"`，走 `forward_native`。纯 PyTorch 的写法能被编译器看懂，和前后的算子融合成一个 kernel；手写 kernel 对编译器是黑盒，融合会断开。`--enforce-eager` 不编译，没有融合的机会，基调变成 `"all"`，走手写的 kernel。

   </details>

8. DeepSeek V4 的 HCA 层每 128 个 token 合存一格，调度器为什么不用知道？一个 256 个 token 的 block 在这一层装几格？

   <details markdown="1"><summary>答案</summary>

   压缩率写在规格的 `tokens_per_state` 里，只影响一个 block 在这一层占多少字节、kernel 写到第几格。调度器仍按 token 数分 block，用的还是 `FullAttentionManager`。256 ÷ 128 = 2，装 2 格。

   </details>

[^q0]: 按差异的性质分三层。**模型层**接住「算什么」的差异：先按架构名找到实现（专用实现、按硬件分目录的实现，或 Transformers backend），再用 `WeightsMapper` 把权重改名、合并、按 rank 切片。**运行时层**接住「状态长什么样」的差异：每层用 `get_kv_cache_config` 声明规格和 manager，调度器和 Worker 按同一份规格算账和分配；这一层横跨控制面和数据面，所以最贵。**算子层**接住「怎么算」的差异：Attention 后端、`CustomOp`、量化方法，每个平台一份。让差异停在尽可能靠上的一层；三层都接住了但不够快，再按硬件特化。详见[第二章](#二模型差异从哪来穿过哪几层)的矩阵和[第三](#三模型层找到模型类装进权重)至[六章](#六抽象的边界仍需特化-kernel)。
[^q1]: 由 `ModelConfig` 回答。它把 `config.json` 和命令行参数合成一份统一的配置：架构名、用途（生成、pooling、draft）、dtype、量化方式、最大上下文、并行相关的派生量；`is_hybrid` 等能力位来自注册表返回的 `_ModelInfo`。之后选类、加载、选后端、算 KV 大小都只看这一份。详见[第三章第 1 节](#1-找到模型类)。
[^q2]: 由注册表按架构名决定，有三种去处：`vllm/model_executor/models/` 下的专用实现、`vllm/models/` 下按硬件分目录的实现、Transformers backend。不在表里时，可以用插件登记，或者由 vLLM 自动尝试 Transformers backend。主进程只在子进程里检查能力并缓存结果，Worker 建模型时才真正 import 类。详见[第三章第 1 节](#1-找到模型类)。
[^q3]: 用能力协议。模型是普通的 `nn.Module`，再声明若干小接口，例如 `SupportsLoRA`、`SupportsPP`、`SupportsQuant`、`MixtureOfExperts`，并提供约定的方法和属性。能不能生成、能不能开 PP 在主进程解析配置时检查；LoRA、EAGLE-3、EPLB 在 Worker 建好模型之后检查。没有声明的能力，引擎直接拒绝。详见[第三章第 1 节](#1-找到模型类)。
[^q4]: 先跑 `vllm serve <model>`。能跑、正确、够快就直接用；公共层拼得出、现有 KV 规格表示得了，就写一个模型文件；否则才扩展运行时或算子。写的时候结构和权重分开验证，再沿验收阶梯逐级打开并行、量化、投机解码、编译，每级只加一个变量。性能优化放在数值正确之后，由 profiling 决定做什么。详见[第七章](#七接入一个新模型的完整路径)。
[^q5]: 十级：注册与能力位 → 随机权重建结构 → 真实权重单卡 → 与 Transformers 对 logprob → 动态 batch 与分段 Prefill → 长时间服务 → 多卡 → 量化 → 前缀缓存与投机解码 → 编译与特化 kernel。每级只加一个变量，失败时就查新加的那一个。最容易漏的是第五级。详见[第七章第 3 节](#3-验收阶梯每级只加一个变量)。
[^q6]: 按「认出模型 → 能力声明 → 权重 → 运行时状态 → 后端与编译」的顺序查。架构不支持看注册表；功能被拒看能力协议；名字对不上、漏加载看权重映射；单卡正确多卡不对看切分；一次 Prefill 正确、分段不对看 KV 规格和位置；换后端或加 `--enforce-eager` 就好，看 kernel 和编译边界。详见[第七章第 6 节](#6-接不上时先查哪一层)。
[^q7]: 三个特性都穿过三层。**MLA**：模型层是 `DeepseekV2MLAAttention`；运行时层加了 `MLAAttentionSpec`（1 个「头」× 576 维，没有 V），管理方式不变；算子层是一组 MLA 后端。**MoE**：模型层是路由器、共享专家和 `FusedMoEFactory`；运行时层是 EP 分组和 EPLB，`SchedulerOutput` 里没有 MoE 字段；算子层是 fused MoE kernel 和跨卡通信。**MTP**：`hf_config_override` 改写架构名，从同一个 checkpoint 建出 `DeepSeekMTP` 当 draft；预算、槽位、回退和 `RejectionSampler` 都复用投机解码的公共机制。**V4**：几个 token 合存一格，规格加 `tokens_per_state`，一层声明几种缓存，仍用原来的 manager；模型代码按硬件分目录；attention 用专用后端，另加压缩和挑选的 kernel；Scheduler 不改。详见[第八章](#八deepseek-v3-和-v4-落在哪几层)。
