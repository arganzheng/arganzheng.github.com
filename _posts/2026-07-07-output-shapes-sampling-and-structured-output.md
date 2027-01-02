---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（13）：输出形态的扩展：采样参数与结构化输出
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
date: 2026-07-07
---

> **更新 @2026-12-26**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **NOTE** 本文基于 vLLM v0.35.0（tag `4cc0dd4`, 2026-12-08）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

引擎要承受四种外部变化：输入、输出、模型、硬件。上一篇[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)讲输入，这一篇讲输出，两者都是**请求级**的变化：同一个 batch 里每个请求都可能不同。部署级的两种变化在[《模型形态的扩展》](/model-shapes-registration-kv-specs-and-kernels.html)和[《硬件形态的扩展》](/hardware-shapes-platform-and-plugins.html)里讲。

引擎对输出的默认约定很简单：每一步，每个请求在 logits 里占一行，从这一行采出一个 token。真实服务里，请求会对这一步提出各种要求：

- 一个请求要 `temperature=0.7, top_p=0.9`，再加 `repetition_penalty=1.1`；
- 另一个要固定 `seed`，结果可复现；
- 第三个要求输出必须是符合某个 JSON schema 的对象；
- 第四个是推理模型，要先自由地思考，再输出 JSON。

它们看起来都只是「采样时改一下 logits」，实际牵动的不止采样器：一个 JSON schema 会让请求在调度器里多出一个等待状态，还会让调度器进程每一步多做一份 CPU 工作；为了随时能算 penalty，Worker 在启动时就要占住几百 MiB 显存。本篇的核心问题是：

> **当每个请求都对输出提出自己的要求时，vLLM 在哪几层处理这些要求？[^q0] 代价分别落在哪里？[^q1]**

先给结论：

- **采样参数**几乎免费：参数写进每个请求固定的槽位，整批 logits 走同一条流水线。
- **依赖历史输出的处理**花的是显存：历史和计数按槽位常驻 GPU，其中 penalties 的计数表最大。
- **结构化输出**花的是 CPU 时间和 TTFT：调度器进程编译 grammar，每一步算一张掩码，Worker 在采样之前把不合法的 token 置为 `-inf`。

> [!NOTE] 两件相关的事在别的文章里
>
> - **投机解码的原理**：它不改变输出分布，只改变一次 forward 产出几个 token，见[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)。它会让一个请求占多行 logits，由此产生的影响在本文第五章讲。
> - **输出解析**：token 采出来之后，API Server 还要把它切成 `content`、`reasoning`、`tool_calls` 交给客户端。那一步不改变任何 token，见[《从 token 到响应》](/tokens-to-response-output-parsing.html)。

## 一、总览：输出的三个默认约定

### 1. 从 hidden_states 到 token

[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html)的 forward 结束在 `hidden_states`，接下来是：

![从 hidden_states 到采样的最后一步](/img/in-post/decoding-extensions-sampling-chain.svg)

这条链对上游有三个隐含约定：

- **① 每个请求一行 logits，每行按同一套规则采样**：`logits` 的形状是 `[num_reqs, V]`，第 i 行属于 batch 里第 i 个请求；
- **② 采样只看这一步的 logits**：这一步怎么采，不看请求过去输出过什么；
- **③ 词表里每个 token 都可能被选中**：Sampler 只决定概率，不排除任何 token。

请求对输出的要求，就是对这三条约定的改写：

| 要求 | 改的是什么 | 哪条约定不再成立 | 例子 |
|---|---|---|---|
| **采样参数** | 分布本身：每个请求按自己的参数改写自己那一行 | ①：每一行有自己的规则 | `temperature`、`top_p` / `top_k` / `min_p`、`seed`、`logit_bias`、`allowed_token_ids`、`logprobs` |
| **依赖历史输出的处理** | 分布本身，但改多少取决于已经输出了什么 | ①、②：要记住每个请求的历史 | 三种 penalty、`bad_words`、`min_tokens`、thinking budget、自定义 logits processor |
| **结构化输出** | 分布的支撑集：把 grammar 当前状态下不合法的 token 置 `-inf` | ③；grammar 随输出推进，也要看历史 | `json`、`json_object`、`regex`、`choice`、`grammar`、`structural_tag` |

Table: 请求对输出的要求，各改写哪条约定

### 2. 本篇的主线

三个约定各对应一章，再放到投机解码、多卡和 PD 分离下。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：本篇主线：三个默认约定各由一章处理，再放到投机解码、多卡和 PD 分离下
flowchart TB
    C1["<b>输出的三个默认约定（第一章）</b><br/>• ① 每个请求一行 logits，每行按同一套规则采样<br/>• ② 只看这一步的 logits，不看历史输出<br/>• ③ 词表里每个 token 都可能被选中"]
    subgraph Q3["三个约定，各对应一章"]
        direction TB
        C2["<b>采样参数（第二章）</b><br/>• 约定 ① 不再成立：每行有自己的温度、top-p、seed<br/>• 参数从请求到 GPU 张量<br/>• Sampler 的流水线与先后顺序<br/>• 一次 kernel 处理不同参数的多行"]
        C3["<b>依赖历史输出的处理（第三章）</b><br/>• 约定 ② 不再成立：要记住请求输出过什么<br/>• 每个请求一个固定槽位，状态常驻 GPU<br/>• penalties、min_tokens、thinking budget<br/>• LogitsProcessor 接口与自定义处理器"]
        C4["<b>结构化输出（第四章）</b><br/>• 约定 ③ 不再成立：不合法的 token 不能选<br/>• 约束生效的四个位置与后端抽象<br/>• 异步编译 grammar、每步填 bitmask、GPU 上打掩码<br/>• reasoning 模式下的跳过、同时设置 min_tokens、代价"]
        C2 -- "有些参数还要看历史" --> C3
        C3 -- "grammar 也随历史推进，<br/>但状态在调度器进程" --> C4
    end
    subgraph PUT["放回真实部署"]
        direction TB
        C5["<b>与投机解码同时开启（第五章）</b><br/>• 一个请求占 1+K 行 logits<br/>• 采样参数按行展开，bitmask 每个位置一行<br/>• 一步之内的顺序"]
        C6["<b>多卡与 PD 分离（第六章）</b><br/>• TP：每个 rank 都采样，或按请求分给各 rank<br/>• PP：末 stage 采样，再广播给其他 stage<br/>• PD：两侧各编译一次 grammar"]
        C5 -- "从单卡到多卡、多实例" --> C6
    end
    C1 -- "请求对输出提出要求，<br/>三个约定逐个不成立" --> Q3
    Q3 -- "几种功能同时打开" --> PUT
    classDef base fill:#f5f5f5,stroke:#616161
    classDef samp fill:#eef5ff,stroke:#5880b4
    classDef hist fill:#f5effa,stroke:#8763a8
    classDef gram fill:#eff9f4,stroke:#4b9477
    classDef put fill:#fff8e1,stroke:#f9a825
    class C1 base
    class C2 samp
    class C3 hist
    class C4 gram
    class C5,C6 put
```

**说明**：

- **输出的三个默认约定**（第一章）：请求对输出提出要求之后，三个约定逐个不成立，下面三章一章处理一个。
- **采样参数**（[第二章](#二采样参数每个请求用自己的规则)）：约定 ① 不成立，改写的是每行的分布。参数按槽位存在 GPU 能直接读的内存里，一次 kernel 处理整批，几乎没有代价。
- **依赖历史输出的处理**（[第三章](#三依赖历史输出的处理)）：约定 ② 不成立，Worker 要为每个请求保存历史和计数。代价是启动时就占住的显存。
- **结构化输出**（[第四章](#四结构化输出每步一张掩码)）：约定 ③ 不成立，改写的是分布的支撑集。grammar 在调度器进程编译、每步填一张掩码，代价落在调度器进程和 TTFT 上。
- **与投机解码同时开启**（[第五章](#五与投机解码同时开启)）：一个请求占 `1+K` 行 logits，前面三章的处理都要按行展开。最后排出一步之内的先后：掩码在最前，拒绝采样在后。
- **多卡与 PD 分离**（[第六章](#六多卡与-pd-分离)）：看谁采样、掩码怎么送、grammar 在哪编译。

### 3. 三个进程的分工

沿请求路径看，这些要求在三个进程里各处理一段：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：对输出的要求在三个进程里各处理一段
flowchart TB
    API["<b>API 进程：先校验，再选后端（第二、四章）</b><br/>• 校验采样参数与 schema<br/>• 为这个请求选结构化输出后端<br/>• tool_choice 在这里被翻成一条约束"] --> SCH["<b>调度器进程：编译一次，然后每步一张掩码（第四章）</b><br/>• 首次要编译 grammar，请求挂在一个等待状态上<br/>• 每步在 CPU 上为每行填一张词表大小的掩码，与 forward 重叠<br/>• 步后推进状态机；开投机时还要先过滤 draft"]
    SCH --> RUN["<b>Worker：按槽位保存参数和状态（第二、三章）</b><br/>• 每个请求占一个固定槽位，参数只写一次<br/>• batch 里的行变了，只换「行 → 槽位」的映射，不搬状态<br/>• penalties 的计数常驻 GPU，每采出一个 token 加 1"]
    RUN --> SMP["<b>Sampler：整批走同一条流水线（第二章）</b><br/>• 掩码在进 Sampler 之前已经打好<br/>• 先改 logits：bias → penalties → bad_words<br/>• 再到自定义处理器、thinking budget<br/>• 然后温度 → min_p → top_k / top_p<br/>• 最后加噪声取最大；温度为 0 的行不加噪声"]
    SMP --> OUT["<b>API 进程：同一串 token 切成三个字段（《从 token 到响应》）</b><br/>• 不改变任何 token<br/>• reasoning 与 tool 两个解析器按流式状态切<br/>• 约束在前、解析在后，两者要配对"]
    classDef cpu fill:#eef5ff,stroke:#5880b4;
    classDef gpu fill:#eff9f4,stroke:#4b9477;
    class API,SCH,OUT cpu;
    class RUN,SMP gpu;
```

**说明**：

- **API 进程先校验再选后端**（[第二章第 1 节](#1-从请求到张量参数经过哪几层)、[第四章第 1 节](#1-约束在哪里生效四个位置)）：这一层拦掉的是参数本身不合法的请求；它也是 `tool_choice` 变成结构化输出约束的地方，所以[《从 token 到响应》第六章](/tokens-to-response-output-parsing.html#六格式写坏了怎么办)讲的解析和第四章的约束在这里就已经相遇。
- **调度器进程编译一次、每步一张掩码**（[第四章](#四结构化输出每步一张掩码)）：结构化输出的代价几乎全在这里：编译几十到几百毫秒，直接加在 TTFT 上。GPU 侧只多一个打掩码的 kernel。
- **Worker 按槽位保存参数和状态**（[第二章第 1 节](#1-从请求到张量参数经过哪几层)、[第三章第 1 节](#1-固定槽位状态不跟着-batch-的行走)）：penalties 的计数表是本篇唯一真正花显存的东西。
- **Sampler 的流水线**（[第二章第 2 节](#2-sampler-的流水线)）：某一步没有请求用到，就整步跳过。
- **API 进程切成三个字段**（[《从 token 到响应》](/tokens-to-response-output-parsing.html)）：约束按哪种格式写，解析就要按哪种格式读，两端对不上，合法的输出也会切错。

### 4. 各模块要做什么

把新增的对象和各模块的改动放在一张表里。代价落在谁身上，看「状态在哪、活多久」一列：

| 模块 | 采样参数与历史处理 | 结构化输出 | 状态在哪、活多久 |
|---|---|---|---|
| API / `InputProcessor` | `SamplingParams.verify()` 校验参数<br/>自定义处理器的 `validate_params()` | `_validate_structured_outputs()` 校验 schema，为请求选后端 | 参数随请求走，整个请求 |
| EngineCore / Scheduler | 不涉及 | `grammar_init()` 异步编译<br/>每步 CPU 填 bitmask，与 forward 重叠<br/>步后 `accept_tokens()` 推进 FSM | 编译结果在 CPU，可被相同 schema 复用<br/>FSM 的状态：整个请求<br/>掩码：一步 |
| KV Cache | 不涉及 | 不涉及 | |
| `ModelRunner` | 请求进来时占一个槽位，写一次参数<br/>每步算「行 → 槽位」的映射 | 采样前在 GPU 上按行打掩码 | 槽位里的参数、历史、计数：在 GPU，整个请求 |
| Sampler | 按固定顺序跑各个处理步骤 | 不变，掩码在 Sampler 之前 | 无 |
| 多卡 | 默认每个 TP rank 都采全部请求；PP 只有末 stage 采样 | `GrammarOutput` 随 RPC 广播给所有 worker | 每个 TP rank 各有一份槽位状态 |
| PD 分离 | 采样参数随请求一起到 D | P、D 各编译一次 grammar | 两个实例各有一份 |

Table: 两类要求在各模块里的处理与新增的状态

**KV Cache 一行是空的**：不同的采样参数、不同的 grammar 产出的都是普通 token，KV 与 prefix cache 不用多加一个键。这和《请求形态的扩展》正好相反，那里 LoRA 和多模态都要往 block hash 里加键。

### 5. 例子：采样一步的开销

用全系列同一个例子：Llama-3-70B、8×H100、TP=8、2050 token prompt、生成 300 token。Llama-3 的词表 `V = 128256`：

- 一行 fp32 logits 是 `128256 × 4 B ≈ 513 KB`；
- 64 个请求的整张 logits 约 33 MB，按 H100 的 3.35 TB/s 读一遍是 0.01 ms；
- 64 个请求的一步 decode，下限是 7.1 ms（[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)里算过）。

读一遍 logits 不到一步的千分之二，所以流水线里多几个 kernel 也看不出来。真正要算账的是另外两项：

1. **计数表**：penalties 要为每个槽位准备一行长度为 V 的计数，启动时就分配好（第三章第 2 节）；
2. **CPU 上的 grammar**：结构化输出每步要在调度器进程里为每个请求填一行 bitmask、推进一次 FSM，请求进来时还要编译 grammar（第四章第 6 节）。

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 采样参数（约定 ①） | 参数从请求到张量<br/>Sampler 的流水线<br/>一次 kernel 处理不同参数的多行<br/>seed 与 logprobs |
| 三 | 依赖历史输出的处理（约定 ②） | 固定槽位<br/>penalties 的计数表<br/>`min_tokens`、`bad_words` 与 thinking budget<br/>LogitsProcessor 接口与自定义处理器<br/>各参数的成本 |
| 四 | 结构化输出（约定 ③） | 约束生效的四个位置<br/>同步、异步调度下各在什么时候填掩码<br/>后端抽象<br/>bitmask 的生成与应用<br/>reasoning 模式下的跳过<br/>同时设置 `min_tokens`<br/>代价 |
| 五 | 与投机解码同时开启 | 采样参数按行展开<br/>bitmask 每个位置一行<br/>一步之内的顺序 |
| 六 | 多卡与 PD 分离 | TP：每个 rank 都采样，或按请求分给各 rank<br/>PP：末 stage 采样再广播<br/>`external_launcher` 与 DP<br/>PD：grammar 在两侧各编译一次 |
| 七 | 本文小结 |  |
| 八 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、采样参数：每个请求用自己的规则

各个参数对分布做什么，[《解码策略》](/decoding-strategies-sampling-and-constrained-generation.html)已经逐个讲过。这里只列一句，后面讲 vLLM 怎样对一批请求同时做：

- **temperature**：logits 除以温度，小于 1 时差距拉大，0 约定为 greedy；
- **top-k / top-p / min-p**：截掉尾部。top-k 留最大的 k 个，top-p 从大到小累加概率到 p 为止，min-p 砍掉低于「最大概率 × min_p」的；
- **logit_bias**：给指定的 token 加一个数；`allowed_token_ids` 只留名单里的 token；
- **seed**：固定随机数，让结果可复现。

### 1. 从请求到张量：参数经过哪几层

一个 `temperature=0.8, top_k=3, top_p=0.9` 的请求，参数经过三层：

1. **API 进程校验**。`InputProcessor` 调 `SamplingParams.verify()`：logprobs 个数不超过 `max_logprobs`、`logit_bias` 和 `allowed_token_ids` 里的 token id 在词表内；要 `thinking_token_budget` 却没配 reasoning parser 的请求也在这里被拒。不合法的请求在进引擎之前就变成一个 400。
2. **Worker 写进槽位**。请求第一次被调度时，`RequestState.add_request()`（`vllm/v1/worker/gpu/states.py`）从空闲槽位里取一个编号 `req_idx`，`SamplingStates.add_request()`（`vllm/v1/worker/gpu/sample/states.py`）把参数写进 `temperature[req_idx]`、`top_p[req_idx]` 等数组。只写这一次，请求结束前都不再动。
3. **每步算一份映射**。这一步的第 i 行 logits 属于哪个槽位，记在 `expanded_idx_mapping[i]` 里。kernel 处理第 i 行时，先查映射，再按槽位取参数。

所以「每个请求有自己的参数」落到实现上是**一个固定的槽位**。batch 里的行每步重排，参数不用跟着动。槽位怎样分配和回收，在第三章第 1 节展开。

### 2. Sampler 的流水线

#### 2.1 处理的先后顺序

`Sampler`（`vllm/v1/worker/gpu/sample/sampler.py`）对整张 logits 依次做几步：

```python title="sampler.py：Sampler.apply_sampling_params() 的顺序（简化）"
def apply_sampling_params(self, logits, expanded_idx_mapping, idx_mapping_np, ...):
    if not np.any(self.needs_logits_processing[idx_mapping_np]):
        return logits                                                # 没有请求要处理：原样返回
    logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)   # 复制一份 fp32

    # logits_processors = [logit_bias, penalties, bad_words, *自定义处理器]
    for processor in self.logits_processors:
        logits = processor.apply(logits, ctx)
    self.thinking_budget_state.apply(logits, ctx)                    # 最后一个改 logits 的

    self.sampling_states.apply_temperature(logits, ...)
    self.sampling_states.apply_min_p(logits, ...)
    return self.sampling_states.apply_top_k_top_p(logits, ...)       # 普通采样时放到抽样前再做
```

画成流程图，整张 logits 从头到尾没有拆成两个 batch：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：Sampler 的流水线：先改 logits，再缩放和截断，最后加噪声取最大
flowchart TB
    L["<b>logits #91;行数, V#93; → 复制成 float32</b><br/>• grammar 掩码在这之前已经打好<br/>• 要 logprobs 时，原始的那份留着用"]
    subgraph EDIT["会改变 argmax 的处理"]
        direction TB
        BIAS["<b>logit_bias</b><br/>• allowed_token_ids：名单外置 -inf<br/>• logit_bias：加偏置<br/>• min_tokens：没到长度，停止 token 置 -inf"]
        PEN["<b>penalties</b><br/>• repetition：乘除<br/>• frequency / presence：减"]
        BAD["<b>bad_words → 自定义处理器</b><br/>• 命中禁词，最后一个 token 置 -inf<br/>• 自定义处理器按注册顺序"]
        TB1["<b>thinking budget</b><br/>• 思考超出预算，只留结束标记"]
        BIAS --> PEN --> BAD --> TB1
    end
    subgraph RAND["不改变 argmax 的处理"]
        direction TB
        TEMP["<b>温度：logits / temperature</b><br/>• 温度为 0 或 1 的行直接返回"]
        MINP["<b>min_p</b><br/>• 低于「最大概率 × min_p」的置 -inf"]
        TKP["<b>top_k / top_p</b><br/>• 自带 Triton kernel，或 FlashInfer"]
        TEMP --> MINP --> TKP
    end
    GUM["<b>加噪声取最大</b><br/>• 随机采样的行：argmax(logits + Gumbel 噪声)<br/>• greedy 的行：不加噪声，就是 argmax(logits)<br/>• 逐行判断，不拆 batch"]
    OUT["<b>输出</b><br/>• sampled_token_ids #91;num_reqs, 1#93;<br/>• top-k logprobs（按 logprobs_mode 取哪份分布）"]
    L --> EDIT --> RAND --> GUM --> OUT
    classDef shared fill:#eef3fb,stroke:#3b6ea5;
    classDef random fill:#fff3e0,stroke:#ef6c00;
    class L,BIAS,PEN,BAD,TB1,GUM,OUT shared;
    class TEMP,MINP,TKP random;
```

**说明**：

- **顺序不能随便换**：`logit_bias` 是加法，repetition penalty 是乘除，先加后乘和先乘后加结果不同，所以列表的顺序就是流水线的顺序。
- **`logit_bias` 一步做三件事**：先处理 `allowed_token_ids`（名单外置 `-inf`），再加 `logit_bias`，最后处理 `min_tokens`（没到最小长度时把停止 token 置 `-inf`）。三者合在一个 kernel 里。
- **thinking budget 放在最后一个改 logits 的位置**：思考超出预算时它要强制输出结束标记，后面不能再有步骤把这个结果改掉。
- **没有请求用到的步骤整步跳过**：每一步先在 CPU 上看一眼这批请求有没有人设了这个参数，没有就不发 kernel。
- **greedy 和随机采样走同一条路**：温度为 0 的行不缩放，也不加噪声，取最大值就是 greedy。

#### 2.2 例子：两个参数完全不同的请求

r0 是 greedy，带 `logit_bias`；r1 设了 `temperature=0.8, top_k=3, top_p=0.9, presence_penalty=0.5`，t2 已经在它的输出里出现过：

{% include anim.html name="output-shapes-sampling-and-structured-output-sampler-steps" title="Sampler 流水线的逐步演示（缩小为 batch 2 行、词表 6 个 token）" %}

**r0 只有一步起作用。** t3 的 logit 是 1，加上 bias 1.5 变成 2.5，超过原来最大的 t1（2）。温度为 0，不缩放、不加噪声，取最大得到 t3。

**r1 每一步都有变化**：

1. **penalties**：t2 出现过，`2.4 − 0.5 = 1.9`；
2. **温度**：整行除以 0.8，t0 是 `2.2 ÷ 0.8 = 2.75`，t2 是 `1.9 ÷ 0.8 ≈ 2.38`，t3 是 `0.6 ÷ 0.8 = 0.75`；
3. **top-k = 3**：只留最大的三个 t0、t2、t3；
4. **top-p = 0.9**：三个的概率是 0.549、0.377、0.074。前两个累加到 0.926，已经超过 0.9，t3 被截掉；
5. **加噪声取最大**：剩 t0 和 t2，抽中 t2，算法在第 4 节。

两行参数完全不同，走的是同一批 kernel。

### 3. 一次 kernel 处理不同参数的多行

#### 3.1 每一行自己查参数

流水线里没有「for req in batch」。以温度为例，kernel 的每个计算单元负责一行里的一段，做的事是：

1. 查 `expanded_idx_mapping`，得到这一行的槽位；
2. 按槽位读温度；
3. 温度是 0 或 1 就直接返回，否则把这一段 logits 除以它。

下图是 4 个请求，槽位分别是 5、3、1、0。槽位 2、4 里是已经结束的请求留下的旧值，没有行指向它们：

![4 行 logits 各自查到槽位，用自己的温度缩放，一次 kernel 处理完](/img/in-post/output-shapes-temperature-rows.svg)

其余步骤也是这个写法。每行多做一次查表，换来整批只发一次 kernel。

#### 3.2 top-k / top-p 有两条实现

每一步按这批请求的情况选一条：

- **自带的 Triton kernel**（`topk_topp_triton.py`）：只做过滤，过滤完再用下面的加噪声取最大来抽样；
- **FlashInfer 的融合 kernel**：过滤和抽样一次做完，更快，但用的是它自己的随机数，也不交出过滤后的 logits。

所以只有这批请求满足下面几条，才会走 FlashInfer：

- 至少有一个请求设了 top-k 或 top-p；
- 没有 greedy 请求；
- 没有请求显式设了 `seed`；
- 没有请求要「处理之后」的 logprobs。

只要有一个请求不满足，整批这一步就改走自带的 kernel。代入一批 64 个请求：

| 这一批 | 走哪条 | 原因 |
|---|---|---|
| 64 个都设了 `top_p=0.9` | FlashInfer | 条件都满足 |
| 其中 1 个换成 greedy | 自带的 kernel，整批 64 个 | 有 greedy 请求 |
| 其中 1 个带了 `seed` | 自带的 kernel，整批 64 个 | FlashInfer 不用请求自己的 seed |
| 64 个都没设 top-k、top-p | 不过滤，直接加噪声取最大 | 没有要过滤的 |

Table: 同一批请求里改一个参数，整批走哪条实现

### 4. 抽样：加噪声取最大

#### 4.1 为什么不按概率直接抽

随机抽样按字面做，要先对整行求和、算出概率，再看随机数落在哪一段。vLLM 用的办法只需要扫一遍：**给每个 token 的 logit 加一个随机数，取最大的那个**。这个随机数按下面的式子算，叫 Gumbel 噪声：

$$
g_i = -\ln(-\ln u_i),\qquad \text{sampled} = \arg\max_i\,(z_i + g_i)
$$

$$u_i$$ 是 0 到 1 之间的均匀随机数，每个 token 各取一个；$$z_i$$ 是处理之后的 logit。这样抽到每个 token 的概率，正好等于 softmax 给它的概率，推导见[《解码策略》](/decoding-strategies-sampling-and-constrained-generation.html#7-抽样按概率抽一个-token)。

#### 4.2 例子：r1 在 t0 和 t2 之间抽

代入 2.2 里的 r1，过滤后只剩 t0 和 t2。每个 token 先取一个均匀随机数，再按上面的式子逐步算：

| token | 处理后的 logit z | 均匀随机数 u | −ln u | 噪声 g = −ln(−ln u) | z + g |
|---|---:|---:|---:|---:|---:|
| t0 | 2.75 | 0.35 | 1.05 | −0.05 | 2.70 |
| t2 | 2.38 | 0.62 | 0.48 | 0.74 | **3.11**，被抽中 |

Table: r1 用加噪声取最大的办法抽样

t0 的 logit 更大，但 t2 这次的噪声也更大，反超了。换一组随机数，结果就可能是 t0：按 softmax 算，两者的概率是 0.59 和 0.41。

#### 4.3 这个写法带来的好处

- **greedy 不用单独处理**：温度为 0 的行不加噪声，取最大就是 greedy；
- **随机数可以现算**：$$u_i$$ 由「seed、token 在序列里的位置、token id」三个数哈希得到（`murmur3_uniform32()`），不需要为每个请求保存随机数发生器。

所以带 `seed` 的请求没有额外的循环。没有带 `seed` 的请求，进来时由 vLLM 分配一个随机的 seed，之后走同一条路。同一个 seed、同一个位置，在哪张卡上算都得到同样的噪声，第六章讲 TP 时会用到这一点。

### 5. logprobs 取的是哪一份分布

`logprobs_mode` 默认是 `raw_logprobs`：返回的 logprobs 来自**处理之前**的 logits，不受 bias、penalty、温度和截断影响。流水线处理的是复制出来的 fp32，原始的那份还在，抽样之后再按被抽中的 token 去取。

要看采样实际使用的分布，把 `logprobs_mode` 设成 `processed_logprobs`。如果你的评测依赖 logprobs，要先确认用的是哪一种。

## 三、依赖历史输出的处理

第二章的参数从头到尾不变，写一次就够。另一类处理要看请求已经输出了什么：

- **三种 penalty** 要知道每个 token 出现过几次；
- **`min_tokens`** 要知道已经输出了多少个；
- **`bad_words`** 要知道最近几个 token 能不能和下一个拼成禁词；
- **thinking budget** 要知道思考从哪里开始、到现在用了多少。

所以 Worker 要为每个请求保存一份随输出变化的状态。先看这份状态放在哪里。

### 1. 固定槽位：状态不跟着 batch 的行走

#### 1.1 哪些状态按槽位存

这里的槽位就是[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#21-每个请求固定占一个-slot)里的 slot：那里存的是已算 token 数和 block 编号，这里看和采样有关的那部分。

每个请求进入 Worker 时领一个槽位编号，用到结束再还回去。槽位总数等于 `max_num_seqs`。按槽位索引的状态有：

- 采样参数：`temperature`、`top_p`、`seeds` 等，每个槽位一个数；
- 历史 token：`all_token_ids`，每个槽位一行，存 prompt 和已经输出的 token；
- penalties 的计数：`output_bin_counts`，每个槽位一行，长度是词表大小；
- 自定义处理器自己的状态。

#### 1.2 请求增删时，槽位不动

batch 里的行则每步重排：`sort_batch_req_ids()` 把带 draft 的请求排在最前，然后是普通 decode，prefill 在最后。行和槽位之间用 `idx_mapping` 对应：

![请求增删时槽位不动，只有行到槽位的映射变化](/img/in-post/output-shapes-request-slots.svg)

**说明**：

- B、D、F 结束，槽位 4、2、0 依次还回空闲列表。列表后进先出，所以新来的 G 拿到最后还回的 0；
- G 把 F 留下的 `min_p` 改写成自己的 0.25，因为它也开了 penalty，还把 `output_bin_counts` 整行清零再重新计数；
- 槽位 2、4 里还留着 D、B 的旧值，没有清。映射里没有它们，kernel 读不到；
- A、C、E 换了行号，槽位没变，它们的状态一个字节都没有搬；
- 这一步只上传 4 个数的映射 `idx_mapping = [5, 3, 1, 0]`。

> [!NOTE] Java 经验参照：对象池里的对象要自己重置
>
> 槽位的用法和对象池一样：借一个编号，用完归还，下一个借到的人看到的是上一个人留下的内容。对象池要求借出时重置所有字段，这里也是：`add_request()` 必须把这个槽位的每一项状态都写一遍，包括「没有设置这个参数」的情况（例外是 penalties 的计数：没开 penalty 就不清，kernel 也不会去读）。漏写一项，不会报错，表现是某个请求用上了上一个请求的参数。
>
> 差别在代价。槽位里的状态是 GPU 上的张量，penalties 的计数表就有几百 MiB，而一步只有十毫秒左右，所以不能靠「每步按当前请求重建一份」来省掉这份心智负担。

### 2. penalties 的计数表与显存占用

#### 2.1 两张表：prompt 出现过哪些，输出各几次

三种 penalty 都从「出现过几次」算出来，公式见[《解码策略》](/decoding-strategies-sampling-and-constrained-generation.html#四重复惩罚)。`PenaltiesState`（`vllm/v1/worker/gpu/sample/penalties.py`）为此保存两张表：

- **`prompt_bin_mask`**：prompt 里出现过哪些 token，每个 token 1 bit，只有 repetition penalty 用；
- **`output_bin_counts`**：输出里每个 token 出现了几次，每个 token 一个 int32。

#### 2.2 计数怎样变化，怎样用到 logits 上

![penalties 的计数表：采出一个 token 就加 1，下一步按计数改 logits](/img/in-post/output-shapes-penalties-counts.svg)

**说明**：

- **进来时算一次**：带 penalty 的请求拿到槽位后，`bincount()` 扫一遍它的 prompt，填好 `prompt_bin_mask`。如果是抢占后重新进来的，已经输出的部分也在这时补进计数；
- **之后每步加 1**：采样结束后，`post_update()` 在 GPU 上把抽中的 token 对应的格子加 1，不经过 CPU；
- **用的时候三步连做**：先按 repetition penalty 乘除，再减 `frequency × 次数`，最后减 `presence`。以 t2 为例，它出现过 2 次：`2.4 ÷ 1.25 = 1.92`，`1.92 − 0.2 × 2 = 1.52`，`1.52 − 0.5 = 1.02`。没有设 penalty 的行直接返回，不读 logits。

#### 2.3 计数表占多少显存

计算本身很便宜，贵的是表：

| 表 | 每个槽位 | 1024 个槽位 |
|---|---|---|
| `output_bin_counts` | `128256 × 4 B = 501 KiB` | **501 MiB** |
| `prompt_bin_mask` | `4008 × 4 B ≈ 16 KiB` | 16 MiB |

Table: penalties 两张表占的显存（V = 128256，每个采样的 rank 各一份）

1024 是 H100 上 `max_num_seqs` 的默认值。这两张表启动时就按最大槽位数分配，**没有任何请求用 penalty 也照样占着**，源码的 TODO 也写着它「很少用到，却可能占掉几 GB」。501 MiB 大约是 5 个请求在一张卡上的 KV（每个 92 MiB）。如果并发上不去 1024，把 `max_num_seqs` 调小就能省下来：256 时是 125 MiB。

### 3. `min_tokens`、`bad_words` 与 thinking budget

这三个不需要计数表，用的是槽位里的历史 token 和长度：

- **`min_tokens`**：进来时算好 `min_len = prompt 长度 + min_tokens`。每步比较这一行的位置，没到就把停止 token 置 `-inf`。
- **`bad_words`**：禁词可能由几个 token 组成。kernel 拿最近的几个 token 去比禁词的前半段，对上了就把最后一个 token 置 `-inf`。上限默认是每个请求 128 个禁词、共 1024 个 token。
- **thinking budget**：`ThinkingBudgetState` 记住最近一次思考开始和结束的位置。从开始算起超过 `thinking_token_budget`，就只留下结束标记，让模型停止思考。它每步从上次扫到的位置接着扫，不重扫整段历史。

它们都没有随词表大小增长的状态，代价可以忽略。

### 4. LogitsProcessor 接口与自定义处理器

#### 4.1 接口：五个方法

`logit_bias`、penalties、`bad_words` 实现的是同一个接口，你自己写的处理器也一样。接口在 `vllm/v1/worker/gpu/sample/logits_processor/interface.py`：

```python title="interface.py：LogitsProcessor 的五个方法"
class LogitsProcessor(ABC):
    def __init__(self, vllm_config, req_states): ...          # 引擎启动时建一次，按 max_num_reqs 分配状态

    @classmethod
    def validate_params(cls, sampling_params): ...            # API 进程调用：参数不合法就抛 ValueError

    def add_request(self, req_idx, sampling_params) -> bool:  # 请求领到槽位时调用，返回是否会改它的 logits
        return True

    def apply_staged_writes(self): ...                        # 有新请求的那一步，forward 之前把 CPU 侧的写入刷到 GPU

    @abstractmethod
    def apply(self, logits, ctx) -> torch.Tensor: ...         # 每步对整张 logits 调用一次
```

#### 4.2 数据从哪里拿

- **不变的东西在 `add_request()` 里写**，按槽位存；
- **每步变的东西从 `ctx` 拿**：`expanded_idx_mapping`（第 i 行属于哪个槽位）、`input_ids`（这一行输入的 token）、`pos`（这一行在序列里的位置）、`expanded_local_pos`（这是该请求的第几行）；
- **历史从 `req_states` 读**：`all_token_ids` 和 `total_len` 已经在 GPU 上，处理器只读不写。

#### 4.3 例子：按请求禁用一个 token

每个请求可以指定一个不许出现的 token。参数走 `SamplingParams.extra_args`，不用改 vLLM。

```python title="自定义处理器：按请求禁用一个 token"
class BanTokenProcessor(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.ban = UvaBackedTensor(req_states.max_num_reqs, dtype=torch.int32)

    @classmethod
    def validate_params(cls, sampling_params):
        ban = (sampling_params.extra_args or {}).get("ban_token")
        if ban is not None and (not isinstance(ban, int) or ban < 0):
            raise ValueError("ban_token must be a non-negative integer")

    def add_request(self, req_idx, sampling_params):
        ban = (sampling_params.extra_args or {}).get("ban_token", -1)
        self.ban.np[req_idx] = ban                  # 没设也要写 -1，盖掉上一个请求留下的值
        return ban >= 0

    def apply_staged_writes(self):
        self.ban.copy_to_uva()

    def apply(self, logits, ctx):
        ban = self.ban.gpu[ctx.expanded_idx_mapping].long()          # [行数]，按槽位取
        add = torch.where(ban >= 0, float("-inf"), 0.0).to(logits)   # 没设的行加 0，等于不变
        return logits.scatter_add_(1, ban.clamp(min=0)[:, None], add[:, None])
```

两处最容易写错：

- `add_request()` 在参数没设时也要写默认值，原因就是上面说的槽位会被回收；
- `apply()` 收到的是整批的行，包括没用这个处理器的请求，要自己按槽位筛出来。

#### 4.4 注册

注册有两种方式，都在引擎启动时加载一次，不能随请求传入：

- 引擎参数 `--logits-processors x.y.z:BanTokenProcessor`；
- Python entry point 组 `vllm.logits_processors`，安装了就自动发现。

> [!NOTE] v0.35.0 不接受的两种情况
>
> - vLLM 早先有另一套接口，处理器靠 `update_state(batch_update)` 跟踪行的变动。按那套接口写的插件加载时就会报错，要按上面的接口改写。
> - pooling 模型不采样，拒绝自定义处理器。

### 5. 各参数的成本

| 参数 | 每步额外工作 | 固定占用 |
|---|---|---|
| `temperature` / `min_p` | 各一个 kernel，逐元素或一次求最大值 | 每槽位一个数 |
| `top_k` / `top_p` | 一个 kernel | 每槽位一个数 |
| `logit_bias` / `allowed_token_ids` / `min_tokens` | 合用一个 kernel，只改名单里的格子（白名单要整行置 `-inf`） | 每槽位最多 1024 / 1024 / 128 个 token id |
| `bad_words` | 一个 kernel，只看最近几个 token | 每槽位最多 1024 个 token id |
| 任一 penalty | 一个 kernel，读一行计数；采样后加 1 | **每槽位 501 KiB，不用也占** |
| `seed` | 无 | 每槽位一个数；但整批不能用 FlashInfer 的融合 kernel |

Table: 不同采样参数的成本

做容量规划时只需要看两件事：penalties 的计数表占多少显存，以及请求里是否普遍带 `seed`、是否混着 greedy。其余都淹没在 forward 里。

## 四、结构化输出：每步一张掩码

结构化输出的原理是**约束解码**：把 JSON schema、正则或语法编译成一台状态机（FSM），每一步问它「从当前状态出发，哪些 token 合法」，把不合法的 logits 置 `-inf`，再照常采样。状态机怎样编译、合法集合怎样算得快，见[《解码策略》第五章](/decoding-strategies-sampling-and-constrained-generation.html#五约束解码结构化输出)。这一章讲 vLLM 把它放在引擎的哪几个位置。

### 1. 约束在哪里生效：四个位置

#### 1.1 从进门到推进状态机

结构化输出用 `SamplingParams.structured_outputs` 指定，支持 `json` / `json_object` / `regex` / `choice` / `grammar` / `structural_tag`。它在请求生命周期上分布在四个位置：

![结构化输出生效的四个位置](/img/in-post/decoding-extensions-structured-output-positions.svg)

#### 1.2 编译是异步的：请求先挂起，不挡别人

JSON schema 编译成 grammar 可能要几十到几百毫秒，甚至更久，如果在调度循环里同步做，整个引擎会为一个请求停摆。所以：

- 编译进线程池，请求进入一个专门的等待状态 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（[《Scheduler》第八章第 2 节](/scheduler-batch-and-fairness.html#2-等待中的三个子状态)）；
- 调度器每步在 `_handle_blocked_waiting_request()` 里看一眼编译好了没有，不等待。好了就把请求放回 `WAITING`；
- 编译抛异常的请求单独失败，不影响别的请求。

代价是这个请求的 TTFT 多了一段编译时间；收益是编译期间其他请求不受影响。编译完以后，每一步的掩码仍可能拖慢同一批的其他请求，见本节 1.3 和 1.4。`external_launcher` 模式是例外，要退回同步编译（见第六章第 3 节）。

#### 1.3 同步调度：forward 发出去，再填掩码

掩码只要在采样之前就绪，不需要在 forward 之前就绪。所以第 ③ 步里先把 forward 发出去，再填掩码，见 `EngineCore.step()`（`vllm/v1/engine/core.py`）：

```python title="EngineCore.step()：forward 与 bitmask 重叠（简化）"
scheduler_output = self.scheduler.schedule(...)
future = self.model_executor.execute_model(scheduler_output, non_block=True)   # 先把 forward 发出去
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)          # GPU 在算 forward 时，CPU 填 bitmask
model_output = self._wait_for_output(future)
if model_output is None:
    model_output = self.model_executor.sample_tokens(grammar_output)            # 掩码在采样前才送到 worker
```

`execute_model` 和 `sample_tokens` 拆成两个 RPC，就是为了留出这段空档（[《GPU 执行（上）》](/gpu-execution-kernels-and-graphs.html#三异步调度gpu-算这一步时cpu-排好下一步)讲过这两次调用）。

![GPU worker 与 CPU 调度器的两条时间线](/img/in-post/decoding-extensions-bitmask-timelines.svg)

**说明**：

- 正常情况：填 bitmask 比 forward 短，被完全遮住，GPU 不多等。
- 异常情况：请求多、K 大、或每步只有几 ms 时，填 bitmask 比 forward 长，GPU 在 idle 段空转等 RPC 2。请求超过 128 个（`fill_bitmask_parallel_threshold`）时，vLLM 改用多个线程并行填；开了投机解码就不能并行，所以 K 大时帮不上忙。

#### 1.4 异步调度（默认）：等上一步的 token 回来才能填

vLLM 默认开异步调度：第 N 步还在算，第 N + 1 步就已经排好、发出去了。没有结构化请求时，forward 和采样一起发，GPU 一步接一步。有结构化请求时，第 N + 1 步的掩码取决于第 N 步采出的 token，而这时它还没回来：

![异步调度下三种情况的时间线：没有结构化请求、掩码填得完、掩码填不完](/img/in-post/output-shapes-async-bitmask-timeline.svg)

对应 `step_with_batch_queue()` 里的顺序：

1. **照常发 forward**。forward 只需要上一步的 token 作输入，它已经在 GPU 上；
2. **采样先记着**。批里有结构化请求的 token 还没回来，调度器就置 `pending_structured_output_tokens`，这一步存进 `deferred_step`，不发 `sample_tokens`；
3. **第 N 步的结果回来**，`update_from_output()` 用 `accept_tokens()` 推进 FSM；
4. **按新状态填掩码**，再发 `sample_tokens`。

**说明**：

- **留给 CPU 的时间变短了**。同步调度时，填掩码可以用满整段 forward；这里取回结果、推进、填掩码、发出都要塞进第 N + 1 步的 forward 里。
- **推迟的是整批**。标志是一批一个，64 个请求里只有 1 个要 JSON，另外 63 个的采样也一起推迟。
- **推迟期间不排新的一步**。Worker 要先收到这一步的 `sample_tokens`，才能接下一步。

### 2. 后端抽象

`vllm/v1/structured_output/backend_types.py` 定义了两层：

```python title="backend_types.py：后端抽象的两层"
@dataclass
class StructuredOutputBackend(ABC):                 # 引擎级，每种后端最多一个
    def compile_grammar(self, request_type, grammar_spec, stop_token_ids=None) -> StructuredOutputGrammar
    def destroy(self)

class StructuredOutputGrammar(ABC):                 # 请求级，一个请求一个
    def accept_tokens(self, request_id, tokens: list[int]) -> bool   # 推进 FSM
    def validate_tokens(self, tokens: list[int]) -> list[int]        # 只校验不推进，返回合法前缀
    def rollback(self, num_tokens: int)                              # 回退 FSM
    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int)  # 填当前状态的掩码
    def is_terminated(self) -> bool
    def reset(self)
```

三个后端：`XgrammarBackend`、`GuidanceBackend`、`OutlinesBackend`。怎样选：

- **引擎参数** `--structured-outputs-config` 里的 `backend` 默认是 `auto`。改成某个具体的后端，全部请求就都用它，不支持的 schema 直接报错；
- **`auto` 时按请求选**：先试 xgrammar，它不支持就换 guidance；guidance 也不支持（schema 里有它不支持的特性，或用的是非 Tekken 的 Mistral tokenizer），再换 outlines；
- **选择发生在 API 进程**，结果写进请求的 `_backend` 字段。引擎侧按这个字段取后端，第一次用到时才创建。所以同一个引擎里，不同请求可以用不同的后端。

> [!NOTE] 一个例外：Mistral 的 Lark 语法直接用 guidance
> 用 Tekken tokenizer 的 Mistral 模型，约束是 Lark 写法的 `grammar` 时（包括 Mistral 的工具解析器自动生成的），`auto` 不试 xgrammar，直接选 guidance。xgrammar 后端没有为 Mistral tokenizer 声明特殊 token，正则里的 `.` 可能匹配到 `[TOOL_CALLS]` 这样的标记。

`validate_tokens()` / `rollback()` 不是 grammar 库的常规接口，它们是为投机解码加的（第五章第 2 节）。

### 3. bitmask 的生成与应用

#### 3.1 掩码的形状：每个 token 一个 bit

一行掩码对应一行 logits，词表里每个 token 占 1 bit，1 是允许，0 是不允许：

![一行掩码的头 8 个 bit：不合法的 token 对应的 logits 置为负无穷，最大值从右花括号变成 4](/img/in-post/output-shapes-bitmask-bits.svg)

**说明**：

- **一行多大**：每 32 个 token 合成一个 int32，`128256 / 32 = 4008` 个 int32，**每行 16 KB**；
- **一个请求几行**：不开投机时占 1 行；开了投机、每步最多 K 个 draft，每个请求固定占 `K + 1` 行，这个行数叫 `mask_stride`。

> [!NOTE] Java 经验参照：预编译只省了一半
>
> 「把 schema 编译成状态机，再逐步用它判断下一个字符合不合法」对着正则预编译的经验很好理解：编译一次、之后反复用，所以编译贵一点没关系。这里只有前半句成立。差别在于**每一步都要把判断结果铺开成一张词表大小的位图**：正则是「拿一个字符来问一次」，这里是「在十几万个候选里标出哪些还合法」，而且 batch 里每个请求各要一张、每步重算一次。所以预编译省掉的是编译，省不掉这份每步的 CPU 工作，它也就成了结构化输出的主要代价。
>
> 另一处差别是编译的位置：它发生在调度器进程里，而且是异步的，期间请求挂在一个等待状态上。相当于第一次调用某个接口时要先在另一个线程里生成一遍代理类，这段时间请求只能等着，全部落在它的 TTFT 上。

#### 3.2 生成：CPU 上逐个请求填

由调度器进程里的 `StructuredOutputManager.grammar_bitmask()` 做：

- 只为本步要采样的结构化请求填。prefill 还没读完的请求不采样，跳过；
- 每个请求调一次 `grammar.fill_bitmask(bitmask, index)`。不需要约束的行（还在思考、grammar 已终止）填全 `-1`，即全部允许；
- 请求数超过 128 且没开投机时，按 16 个一组投进线程池并行填；
- 填完转成 `np.ndarray` 再发给 Worker，跨进程序列化更快。

#### 3.3 应用：掩码的行怎样找到 logits 的行

Worker 里由 `StructuredOutputsWorker.apply_grammar_bitmask()`（`vllm/v1/worker/gpu/structured_outputs.py`）做。掩码按「调度器填的顺序」排，logits 按「这一步 batch 的顺序」排，两边行数也不同。Worker 不重排掩码，只另外算一份映射：

1. 把 bitmask 原样拷到 GPU；
2. 为每一行掩码算一个数 `请求在 batch 里的位置 × mask_stride + 第几行`，也拷到 GPU；
3. 一个 kernel 处理全部行：由这个数还原出请求和行号，再查 `cu_num_logits`（每个请求的 logits 从第几行开始），得到要改的 logits 行，把 bit 为 0 的 token 置 `-inf`。请求没有那么多行时，多出来的掩码行直接跳过。

**例子**：K = 2，三个请求。A 不用结构化输出但带 1 个 draft，B 用 JSON 约束、没有 draft，C 用 JSON 约束、带 2 个 draft。调度器按 `[C, B]` 的顺序填，batch 却按 `[A, B, C]` 排：

![三个请求的 bitmask 怎样找到自己的 logits 行](/img/in-post/output-shapes-bitmask-mapping.svg)

**说明**：

- 掩码第 0 行的映射是 `2 × 3 + 0 = 6`：除以 3 得到请求 2（C）的第 0 行，C 的 logits 从第 3 行开始，所以改第 3 行；
- B 没有 draft，只用 3 行里的第 1 行，后两行超出它的 logits 行数，kernel 跳过；
- A 没有掩码，它的 logits 不会被碰到。

> [!NOTE] 掩码对 logprobs 的影响
> 掩码作用在**进 Sampler 之前的 logits** 上，而且是原地改。所以 `raw_logprobs` 模式下返回的 logprobs 是打掩码之后、其他处理之前的分布。

#### 3.4 每步的开销

64 个请求，全部开 JSON 约束、不开投机：每步 CPU 填 64 行，传 `64 × 16 KB ≈ 1 MB` 到 GPU，再用一个 kernel 扫 33 MB 的 logits。

### 4. reasoning 模式下的跳过

推理模型（DeepSeek-R1 一类）的输出前半段是 `<think>…</think>`，用户要的 JSON 在后面。如果从第一个 token 就打掩码，模型连思考都得用 JSON 写。所以配了 `--reasoning-parser` 之后，掩码从思考结束的地方才开始：

- **还在思考**：这一行填全 `-1`，不约束，FSM 也不推进；
- **这一步出现了结束标记**：从标记后面那个 token 起开始约束，也只把标记之后的 token 喂给 `accept_tokens()`；
- **思考结束之后**：每行都约束。

起点由 `_get_constraint_bounds()` 算出。例如这一步输出了 `[嗯, </think>, {]`，起点就是下标 2，grammar 只吃进 `{`。想让思考部分也受约束，设 `enable_in_reasoning=True`。

> [!NOTE] 没有专门结束标记的模型，以及解析器的两个实例
>
> - 有些模型没有专门的结束标记，输出 tool call 的开头就算思考结束。这个 token 同时是正文的第一个 token，如果 grammar 不允许以它开头，思考阶段就会先把它屏蔽掉，避免输出到这里才发现不合法。
> - 这里的 `ReasoningParser` 和 API Server 用来把思考内容切进 `reasoning` 字段的是同一个类、同一个启动参数，但在两个进程里各有一个实例；「推理是否已结束」的初值由 API Server 从 prompt 算出、随请求带进来，见[《从 token 到响应》第四章](/tokens-to-response-output-parsing.html#四切出思考过程)。

### 5. 同时设置 `min_tokens`

两个要求可能冲突：JSON 已经写完，grammar 只允许 EOS；`min_tokens` 还没到，又把 EOS 置成 `-inf`。这一行就全是 `-inf`，没有 token 可选。

vLLM 的处理是**语法优先**：`logit_bias` 那个 kernel 在屏蔽停止 token 之后，检查带结构化输出的行是不是全空了，全空就把停止 token 恢复。结果是请求提前结束，输出短于 `min_tokens`，但 JSON 是完整的。

### 6. 代价

| 项 | 量级 | 谁付 | 何时付 |
|---|---|---|---|
| grammar 编译 | 简单 regex / choice：毫秒级；复杂 JSON schema：几十到几百毫秒，极端情况秒级 | 该请求的 TTFT | 请求进入时，异步 |
| bitmask 分配 | `max_num_seqs × (1+K) × 16 KB`；1024 个槽位、K = 3 时约 64 MB | 调度器进程的内存，Worker 的显存各一份 | 一次 |
| 每步填充 | 每请求每位置一次 `fill_bitmask`（数十微秒量级），投机下再加最多 K 次 `accept_tokens` 和 1 次 `rollback` | 调度器进程 CPU，与 forward 重叠 | 每步 |
| 异步调度下推迟采样 | 推进加填充比 forward 长多少，GPU 就空等多少 | 整批请求，包括没用结构化输出的 | 每步 |
| 每步传输 | `请求数 × (1+K) × 16 KB`，序列化 + 拷到 GPU | IPC 与 PCIe | 每步 |
| 每步掩码 | 一个 GPU kernel，只改结构化请求的行 | GPU | 每步 |
| FSM 推进 | `accept_tokens()`，微秒级 | 调度器进程 | 每步之后 |

Table: 结构化输出的代价

结构化输出的开销几乎全在 CPU 和延迟上，GPU 侧近乎免费。当调度器进程是瓶颈（大 batch、小模型、每步只有几毫秒）时，每步几毫秒的 CPU 填充就不再能被 forward 遮住。

## 五、与投机解码同时开启

前面三章都按「每个请求一行 logits」讲。开了投机解码，一个带 K 个 draft 的请求要一次验证 K 个位置，再加一个 bonus 位置，占 `K + 1` 行。投机解码本身（draft 从哪来、预算与回滚、拒绝采样）见[《GPU 执行（下）》](/gpu-execution-speculative-decoding.html)，这一章只看多行带来的影响。

### 1. 采样参数按行展开

拒绝采样要保证输出分布不变，前提是每个位置用来验证的分布，就是这个请求真正的采样分布。所以**每一行都要走完整的处理流程**，不只是最后一行。

第二章的映射正好够用：`expanded_idx_mapping` 本来就是「行 → 槽位」，一个请求占几行，就把它的槽位重复几次。再加一个 `expanded_local_pos`，说明这是该请求的第几行：

![投机解码下一个请求占多行：映射重复槽位，penalties 补上前面的 draft](/img/in-post/output-shapes-spec-rows.svg)

**说明**：

- **只看参数的步骤**（温度、min-p、top-k / top-p、`logit_bias`）不用改：第 3、4、5 行都查到槽位 0，取到同一份参数；
- **要看历史的步骤**得把前面的 draft 也算进去。C 的第 5 行是在「假设 d1、d2 都被接受」之后采样，历史就是「已输出 + d1 + d2」。penalties 的 kernel 先取常驻的计数，再把前面几行的 draft 临时加上，不写回去，因为 draft 可能被拒绝；
- `min_tokens`、`bad_words`、thinking budget 也按同样的办法把 draft 算进历史。

所有行处理完，`RejectionSampler`（`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`）再逐个位置验证。

因为 `ctx` 里带着这份映射，自定义处理器也知道每一行属于谁。所以 **开投机解码时，`min_p`、`logit_bias` 和自定义处理器都能照常使用**，前端不会拒绝。写自定义处理器时要注意：依赖历史的，得自己从 `ctx.input_ids` 里补上前面的 draft。

代价是要处理的行变多了。64 个请求、K = 3 是 256 行，复制成 fp32 要 131 MB。为了控制这份临时显存，验证按块进行，每块的 logits 不超过 1 GB。

### 2. bitmask 每个位置一行

每个位置的合法 token 集合取决于前面的 draft，所以掩码也要一个位置一行。先过滤 draft，再沿着 draft 逐行填。

#### 2.1 draft 先过一遍 grammar

两种调度方式做法不同：

- **同步调度时截短**：`Scheduler.update_draft_token_ids()` 拿到 draft 后，对结构化请求调 `trim_spec_tokens()`：用 `grammar.validate_tokens()` 找出合法的最长前缀，**只看不推进**，把前缀之后的截掉，只多留一个不合法的。留这一个是安全的，它在 GPU 上会被掩码挡住，必定被拒绝，那个位置再按掩码后的分布重采一个合法的（recovered token）。
- **异步调度时不能截**：draft 的个数在调度时已经定下，只能原样保留；不够的位置补 `-1`。

#### 2.2 一边假设 draft 被接受，一边填掩码

`grammar_bitmask()` 对每个请求做：

1. 按当前状态填第 0 行；
2. `accept_tokens([d1])` 推进，填第 1 行；
3. 依次类推，直到填完 bonus 行；
4. **`rollback()` 全部回退**，因为 draft 还没有真的被接受。

遇到不合法的 draft 或 `-1`，它自己那一行照常约束，之后各行（包括 bonus 行）全部放开。放开没有风险：这个 draft 必定被拒绝，后面的行不会产生输出。

于是 FSM 每步最多被推进 K 次再回退 K 次，CPU 成本随 K 增长。推进和回退是有状态的，不好切成独立任务，所以开投机时不走并行填充。

#### 2.3 例子：K = 3 的四行掩码

grammar 是 `{"n": <整数>}`，请求已经输出了 `{"n":`，draft 是 `[4, 2, }]`（K=3）：

{% include anim.html name="output-shapes-sampling-and-structured-output-spec-bitmask-steps" title="沿 draft 逐行填 bitmask、rollback、再按实际输出推进的逐步演示（一个请求、K = 3，只画 6 个 token 列）" %}

**说明**：

- **四行掩码对应四个不同的 FSM 状态**，这就是「每个位置一行」的含义。S0、S1、S2 下各填 `d1`、`d2`、`d3` 那个位置的行，S3 填 bonus 行；
- **S3 还没有终止**：`}` 之后 grammar 只允许 EOS，所以 bonus 行只有 EOS 是 1；
- **最后要退回 S0**。这一路推进全是**假设** draft 会被接受得出的，所以最后必须 `rollback` 回 S0，等拒绝采样给出真正接受了几个，再由调度器推进一次。

如果 draft 换成 `[4, x, }]`，x 不合法，两种调度方式填的行数不同：

| 行 | 同步调度：截成 `[4, x]` | 异步调度：保留 `[4, x, }]` |
|---|---|---|
| 第 0 行 | 按 S0 约束，4 合法 | 按 S0 约束，4 合法 |
| 第 1 行 | 按 S1 约束，x 被挡住 | 按 S1 约束，x 被挡住 |
| 第 2 行 | bonus 行，放开 | `}` 的行，放开 |
| 第 3 行 | 没有这一行 logits，kernel 跳过 | bonus 行，放开 |

Table: 第 2 个 draft 不合法时的四行掩码

两种情况都只推进了 1 次，所以 `rollback(1)`；x 必定被拒绝，放开的行不会产生输出。

#### 2.4 为什么输出一定合法

掩码打在所有行上，拒绝采样看到的已经是去掉非法 token 的分布，所以**接受的 draft 与 recovered token 都一定合法**。如果 `accept_tokens()` 仍然返回 False，说明出了不该发生的错，vLLM 会记一条 error 并把请求置为 `FINISHED_ERROR`。

> [!NOTE] 和 reasoning 模式叠加
> 一个 draft 窗口可能刚好跨过思考结束标记。`_get_constraint_bounds()` 会在这几个 draft 里找到结束的位置，只对它之后的行加约束。

### 3. 一步之内的顺序

下图按一步（`EngineCore.step()`）的时间轴，画的是**结构化输出 + 投机解码 + penalties 同时开启**的一步。不开投机时，去掉其中的 draft 预留、`RejectionSampler` 和 `propose()`，剩下的就是结构化输出 + 普通 Sampler 的顺序。

![结构化输出、投机解码与 penalties 同时开启时一步之内的顺序](/img/in-post/decoding-extensions-one-step-order.svg)

**① `Scheduler.schedule()`，CPU**

1. `num_new_tokens = 1 + K`，预算不够则截断 K；
2. `allocate_slots(..., num_lookahead_tokens=K)`，为 draft 预留槽位；
3. 只调度 grammar 已就绪的结构化请求；
4. 发 RPC 1：`execute_model(non_block)`，拿到 future，不等 GPU。

**② `Scheduler.get_grammar_bitmask()`，CPU，GPU 同时在 forward**

1. 对每个请求沿 draft 推进 FSM，`fill_bitmask` 共 1 + K 次，再 `rollback(K)`；
2. 得到 `GrammarOutput(request_ids, bitmask)`；
3. GPU 这边，forward 算出 `num_reqs × (1 + K)` 个位置的 logits；
4. `future.result()` 等 forward 结束，发 RPC 2：`sample_tokens(grammar_output)`。

**③ `GPUModelRunner.sample_tokens()`，GPU**

1. `apply_grammar_bitmask(logits)`：不合法的 token 置 `-inf`；
2. `RejectionSampler` 让所有行走同一条链：`logit_bias → penalties → bad_words → 自定义处理器 → thinking budget → 温度 → min_p → top_k / top_p`；
3. `rejection_sample()` 逐个位置验证，得到 `[batch, K + 1]`：前面的位置都接受了才轮到下一个，第一个被拒绝的位置采一个 recovered token，全部接受则再采一个 bonus；
4. `speculator.propose()` 用这一步的 hidden states 和刚采出的 token，猜下一步的 draft；
5. 返回 `ModelRunnerOutput`，里面有 `sampled_token_ids`，不含 draft。

**④ `Scheduler.update_from_output()`，CPU**

1. `num_computed_tokens -= num_rejected`，被拒绝的 draft 的 KV 作废；
2. `SpecDecodingStats.observe_draft()` 记录接受率；
3. `grammar.accept_tokens(new_tokens)`，FSM 真正推进；
4. `post_step()` 另外取回 draft，用 `trim_spec_tokens()` 过滤；
5. 回到 ①，进入下一步。

**说明**：

1. 掩码在最前（③ 的第一步），所以后面所有处理步骤和拒绝采样看到的都是去掉非法 token 之后的分布；
2. draft 在采样之后立刻产生（③ 的最后一步），但不随采样结果返回。④ 之后，引擎在 `post_step()` 里另外取回 draft，用 `trim_spec_tokens()` 过滤，才成为下一步的输入；
3. FSM 的真正推进只发生在 ④ 的 `accept_tokens()`；② 里为填掩码做的推进全部 `rollback`。

上面是同步调度。异步调度（默认）有三处不同：

| | 同步调度 | 异步调度 |
|---|---|---|
| draft 何时取回 | ④ 之后，`post_step()` 里取，再排下一步 | 下一步已经先排好了，位置按 K 个留着；填掩码之前才拿到真正的 draft |
| 不合法的 draft | 截短，只多留一个 | 不能截，不够的位置补 `-1`（[本章第 2 节](#21-draft-先过一遍-grammar)） |
| 掩码何时填 | 这一步的 forward 期间 | 上一步的结果回来、FSM 推进之后，仍在这一步的 forward 期间（[第四章第 1 节](#14-异步调度默认等上一步的-token-回来才能填)） |

Table: 同步与异步调度下，一步的顺序有哪些不同

## 六、多卡与 PD 分离

[《Multi-GPU》](/multi-gpu-scaling-strategies.html)和[《PD 分离》](/prefill-decode-disaggregation.html)讲的都是「一个模型、一串 token」怎么拆到多张卡、两个实例上，没有讨论采样参数和 grammar。把它们放回去，要回答的是：logits 在哪张卡上、谁来采样、掩码怎么送到、grammar 在哪里编译。

### 1. TP：每个 rank 都采样，或按请求分给各 rank

TP 下 `lm_head` 按词表切，每张卡只算出 `[num_tokens, V / tp]` 的一片 logits。采样要看完整的一行，所以要先通信。有两种做法：

![TP 下的两种采样方式：每个 rank 采全部请求，或每个 rank 采一部分请求](/img/in-post/output-shapes-tp-sampling.svg)

#### 1.1 默认：每个 rank 都采全部请求

1. `tensor_model_parallel_all_gather` 让每个 rank 都得到完整的 `[num_tokens, V]`（`Platform.use_all_gather()` 默认为真，CUDA 平台没有覆盖它）；
2. 每个 rank 打同一张掩码、跑同一个 Sampler，采出同样的 token，只有 `output_rank` 把结果发回调度器。

为什么不让一个 rank 采样、再广播结果？因为下一步的输入 token 每个 rank 都要用，异步调度下采出的 token 直接留在 GPU 上作为下一步的输入，各 rank 自己采就省掉了一次广播。

#### 1.2 各 rank 为什么采出同一个 token

前提是 8 个 rank 采出同一个 token，否则下一步的输入就对不上。logits 相同、处理步骤相同，剩下的是随机数：

- **自带的 kernel**：噪声由 seed 和位置算出，seed 相同结果就相同。没带 `seed` 的请求，seed 由各 rank 自己用 `np.random` 取，而 `GPUWorker` 初始化时各 rank 用同一个种子设过随机状态，所以取到的也相同；
- **FlashInfer 的 kernel**：用 PyTorch 的随机状态，同样靠初始化时对齐。

#### 1.3 可选：按请求分给各 rank

设 `enable_batch_sharded_sampling=True`：

1. 请求按「batch 位置 mod TP 数」分给各 rank；
2. 用 all-to-all 代替 all-gather：每个 rank 只收自己那几个请求的完整 logits；
3. 各采各的，再 all-gather 采样结果。

它省的是通信量和重复的采样计算，多出来的是最后一次很小的 all-gather。能不能用，分两种情况：

- **下面几种配置，启动就报错**：TP 数是 1；`max_num_seqs` 小于 TP 数；`max_logprobs` 是 `-1`；开了 `return_sampling_mask`；开了 LoRA 而且目标里有 `lm_head`（没指定 `target_modules` 也算有）。
- **模型没有实现 `compute_logits_local()`**，只打一条警告，退回每个 rank 都采样。

#### 1.4 两种方式的通信量

64 个请求、TP=8，bf16 的完整 logits 是 `64 × 128256 × 2 B ≈ 16.4 MB`，每卡算出其中 2.05 MB。

| | 每个 rank 收到 | 每个 rank 采样 |
|---|---|---|
| 默认 | 其他 7 卡的 `7 × 2.05 ≈ 14.4 MB` | 64 个请求 |
| 按请求分 | 自己 8 个请求的 `7 / 8 × 2.05 ≈ 1.8 MB` | 8 个请求 |

Table: 两种采样方式每步的通信量与工作量

#### 1.5 掩码怎样送到各 rank

`GrammarOutput` 是 `sample_tokens` 这次 RPC 的参数，写进共享内存一次，所有 worker 读到同一份，就是[《Multi-GPU》第七章](/multi-gpu-scaling-strategies.html#3-一步怎样发下去收回来)里 `execute_model` 走的那条路。按请求分的时候，每个 rank 再从里面挑出自己那几个请求的行。

### 2. PP：末 stage 采样，再广播给其他 stage

PP 下 logits 只在最后一个 stage 产生（[《Multi-GPU》第四章](/multi-gpu-scaling-strategies.html#四pp-pipeline-parallelism按层分成-stage)）。`sample_tokens(grammar_output)` 照样发给所有 worker，但各 stage 做的事不同：

- **末 stage**：打掩码、采样，然后 `PPHandler.broadcast()` 把结果广播出去：采出的 token、每个请求采了几个、拒绝了几个。开了投机解码，再广播下一步的 draft；
- **其他 stage**：没有 logits，`PPHandler.receive()` 收下这些数，更新自己槽位里的历史和长度。第一个 stage 要用采出的 token 拼下一步的输入。

广播走单独的 stream 和通信组，不和 stage 之间传 hidden states 的通信排队。收到的结果也不马上用，要等流水线转完一圈、轮到这批请求的下一步时才取出来。整批都在 prefill 中途、没有产出时，两边都跳过广播。

### 3. `external_launcher` 与 DP：谁有自己的调度器

结构化输出的状态在调度器进程里，所以关键是有几个调度器：

1. **`external_launcher`：每个 TP rank 一个调度器。** 各 rank 必须在同一步做出同样的调度决定。异步编译让请求在不同 rank 上于不同时刻变成可调度，打破这个前提，会导致死锁。所以这种模式下 `grammar_init()` 就地同步编译，编译时间不再藏在后台线程里。
2. **DP：每个 DP rank 一个 EngineCore、一个调度器。** 请求被路由到哪个 rank，grammar 就在哪个 rank 编译、推进。xgrammar 的编译器开了缓存（上限 `VLLM_XGRAMMAR_CACHE_MB`，默认 512 MB），同一个 schema 第二次编译几乎免费，但缓存是每个引擎自己的：同一个 schema 打到 4 个 DP rank 上，会各编译一次。

### 4. PD 分离：grammar 在两侧各编译一次

#### 4.1 采样参数随请求走，grammar 要重新编译

[《PD 分离》的交接契约](/prefill-decode-disaggregation.html#1-一次请求的交接契约传什么何时可用何时释放)里有一行「请求执行可接续：采样和停止参数、输出预算」。采样参数是请求字段，随请求本身到达 D，不需要额外交接；grammar 不一样，它是**每个实例自己编译、自己推进的状态**。

以 vLLM 自带的 NIXL toy proxy（`tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`）为例：

1. 它把原请求改成 `max_tokens=1`、`stream=False` 发给 P；
2. P 返回后，再把原请求加上 P 给的 `kv_transfer_params` 发给 D。

发往 P 之前，它会去掉 `min_tokens`，因为和 `max_tokens=1` 矛盾；结构化输出参数没有去掉，所以 P 和 D 都会编译一次。

#### 4.2 两次编译都加在 TTFT 上

![PD 分离下带 JSON schema 的请求：P 上编译完才能 prefill，D 上再编译一次才能拉取 KV](/img/in-post/output-shapes-pd-grammar-ttft.svg)

**说明**：

- **P 上推迟 prefill**：请求先进 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`，grammar 就绪之前不会被调度。P 用掩码采出的那 1 个 token 不会返回给客户端；
- **D 上推迟拉取 KV**：D 收到请求时提交编译；发起 KV 拉取要等调度器把请求从 waiting 队列取出，而 grammar 未就绪的请求走不到这一步。所以 D 上的编译和 KV 传输是串行的；
- **首 token 由 D 产生**、受 D 的掩码约束，P 上那次编译只是为了让 P 能调度这个请求。

#### 4.3 怎样少编译一次

1. 重复的 schema 在各实例的 xgrammar 缓存里命中，第二次之后编译几乎免费；
2. P 那次编译可以由 proxy 省掉：像处理 `min_tokens` 一样，在发往 P 的请求里去掉结构化输出参数，P 采出的那个 token 反正会被丢弃。

#### 4.4 penalties 的历史从哪里开始算

toy proxy 丢弃 P 的输出 token，D 从空的输出历史开始生成，计数与不分离时一致。若改成 P 流式返回首 token，`min_tokens`、penalties、grammar 都要把这个 token 计入。故障恢复时同理：[流式续接](/prefill-decode-disaggregation.html#5-失败与状态恢复交接失败节点故障与流式续接)换一个实例，意味着用已提交的输出把 grammar 重新推进一遍。

## 七、本文小结

- 引擎对输出有三个默认约定：每个请求一行 logits、按同一套规则采样；采样不看历史；每个 token 都可能被选中。请求对输出的要求逐个改写它们，但都不影响 KV 怎么存。
- **采样参数**写在每个请求固定的槽位里，每步只算一份「行 → 槽位」的映射。整批走一条流水线：先改 logits，再缩放和截断，最后加噪声取最大，greedy 和随机采样不用分开。
- **依赖历史输出的处理**也按槽位保存状态，常驻 GPU。真正花显存的只有 penalties 的计数表：V = 128256、1024 个槽位时 501 MiB，不用也占。自定义处理器用同一套接口，`add_request()` 里要把槽位的旧状态全部盖掉。
- **结构化输出**分布在四个位置：API 进程选后端；调度器进程异步编译；每步在 CPU 上填 bitmask、与 forward 重叠，Worker 用一个 kernel 打掩码；步后推进 FSM。成本几乎全在 CPU 与 TTFT 上。
- **与投机解码同时开启**时，一个请求占 `K + 1` 行。采样参数按映射展开，历史补上前面的 draft；bitmask 每个位置一行，假设推进之后全部 `rollback()`。
- **多卡与 PD**：TP 默认每个 rank 各采一遍，也可以按请求分；PP 由末 stage 采样再广播；PD 下 grammar 在 P、D 各编译一次，两段都加在 TTFT 上。

## 八、自测

1. 自定义处理器的 `add_request()` 里，请求没有设置你的参数时，为什么也要往槽位里写默认值？

   <details markdown="1"><summary>答案</summary>

   槽位会被回收：上一个请求结束后，它写在这个槽位里的值还在。新请求领到同一个编号，如果不写，`apply()` 按槽位取到的就是上一个请求的参数。这种错不会报错，只会让某些请求的输出悄悄不对。

   </details>

2. 服务里没有任何请求用 penalty，它还有代价吗？

   <details markdown="1"><summary>答案</summary>

   几乎没有计算代价：每步先在 CPU 上看这批请求有没有人用，没有就不发 penalties 的 kernel；只是采样后更新状态时，顺带给计数表加 1。但有显存代价：`output_bin_counts` 启动时就按 `max_num_seqs × V` 个 int32 分配。V = 128256、`max_num_seqs = 1024` 时是 501 MiB，每个采样的 rank 各一份。并发用不到 1024 时，调小 `max_num_seqs` 可以省下来。

   </details>

3. 开了投机解码，一个带 `presence_penalty` 的请求本步有 2 个 draft。第 3 行（bonus 行）的 penalty 按哪些历史计算？算完要写回计数表吗？

   <details markdown="1"><summary>答案</summary>

   按「已输出的 token + d1 + d2」计算，因为 bonus 行是在两个 draft 都被接受的前提下采样的。不写回：draft 可能被拒绝。计数表只在采样结束后，按真正采出的 token 更新。

   </details>

4. 结构化输出的成本落在哪一侧？在 TP = 8 的默认部署里，掩码在几张卡上打？

   <details markdown="1"><summary>答案</summary>

   几乎全在 CPU 和 TTFT：grammar 编译（异步，请求在专门状态里等待，时间加在该请求的 TTFT 上）、每步调度器进程填 bitmask（与 forward 重叠）、步后推进 FSM；GPU 只有一个打 `-inf` 的 kernel。

   TP = 8 时 8 张卡都打：logits 被 all-gather 到每个 rank，`GrammarOutput` 随 `sample_tokens` RPC 广播给所有 worker，每个 rank 各自打掩码、各自采样。打开 `enable_batch_sharded_sampling` 后，每个 rank 只打自己分到的那几个请求。

   </details>

5. 按 toy proxy 部署 PD 分离时，一个带 JSON schema 的请求的 grammar 编译几次、分别在哪里拖慢了 TTFT？

   <details markdown="1"><summary>答案</summary>

   两次。P 上请求要等 grammar 就绪才会被调度，编译时间落在 P 的排队里，推迟 prefill；D 上请求同样先等 grammar，KV 拉取要等请求被调度器取出时才发起，所以编译串在 KV 交接之前。P 采出的那个受约束的 token 会被丢弃，P 的编译可以由 proxy 去掉结构化输出参数省掉。

   </details>

[^q0]: 三类要求，各落在不同的层。**采样参数**（温度、top-p、`logit_bias`、`seed` 等）：前端校验，Worker 按槽位存一次，Sampler 每步按「行 → 槽位」的映射取用（[第二章](#二采样参数每个请求用自己的规则)）。**依赖历史输出的处理**（penalties、`min_tokens`、thinking budget、自定义处理器）：历史和计数按槽位常驻 GPU，采出一个 token 更新一次（[第三章](#三依赖历史输出的处理)）。**结构化输出**：前端选后端，调度器进程异步编译、每步填 bitmask、步后推进 FSM，Worker 在采样前打掩码（[第四章](#四结构化输出每步一张掩码)）。开投机解码后按行展开（[第五章](#五与投机解码同时开启)）；多卡下默认每个 TP rank 各自采样、PP 由末 stage 采样，PD 下 grammar 在 P、D 各编译一次（[第六章](#六多卡与-pd-分离)）。KV Cache 一层不需要改。

[^q1]: **采样参数**几乎免费：每步多几个 kernel，相对一次 forward 可以忽略（[第一章第 5 节](#5-例子采样一步的开销)）。**penalties** 花的是显存：计数表按最大槽位数分配，V = 128256、1024 个槽位时 501 MiB，不用也占（[第三章第 2 节](#2-penalties-的计数表与显存占用)）。**结构化输出**花的是 CPU 和 TTFT：编译几十到几百毫秒加在该请求的 TTFT 上，每步填 bitmask 由调度器进程付、与 forward 重叠；GPU 只有一个掩码 kernel（[第四章第 6 节](#6-代价)）。PD 分离下编译付两次（[第六章第 4 节](#4-pd-分离grammar-在两侧各编译一次)）。
