---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（09）：请求形态的扩展：multi-LoRA 与多模态
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-11
---

> **更新 @2026-12-11**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。


前八篇——调度、KV Cache、GPU 执行，再到多卡与 PD 分离——讲的都是一个固定的服务如何算得更快、扩得更大。从这一篇起的四篇换一个方向，看引擎如何承受四种外部变化，以及每种变化应该停在哪一层：先是请求级的变化——输入在变（本篇）、[《输出在变》](/output-changes-sampling-and-structured-output.html)，同一个 batch 里每个请求都可能不同，引擎必须逐请求处理；再是部署级的变化——模型在变（[《模型适配》](/model-adaptation-architecture.html)）、硬件在变（[《硬件解耦》](/hardware-abstraction-and-portability.html)），一个实例启动时就定下，引擎要在接口层把它们隔离开。

请求级变化的起点，是同一个 batch 里的请求不再长得一样。前八篇的执行链路（API 进程把请求变成 token id → Scheduler → `Worker + ModelRunner`）有一个没有说出口的假设：**服务里只有一个模型、一份权重，每个请求就是一串 token id**。调度器按 token 分预算，KV Cache 按 token 分块，model runner 把所有请求的 token 拍平成一条 `input_ids` 送进同一个 forward。

这个假设在两种很常见的请求上破了：

- **multi-LoRA**：同一个 batch 里，请求 A 用客服 adapter，请求 B 用代码 adapter，请求 C 不用 adapter。基座权重是同一份，但每一行 token 要乘的"权重"不再相同；
- **多模态**：请求带了两张图。prompt 里对应位置的 token 不是从 embedding 表里查出来的，而是一个 ViT 算出来的；这个 ViT 有自己的计算预算和显存，它的输出要在 prefill 时正好接到 decoder 的输入上。

两者看起来是两个功能，但它们破坏的是同一组假设、也都在同一组位置被缝回去：请求对象多了几个字段，prefix cache 的哈希多了几个键，调度器多了一种预算，model runner 在 `input_ids → embedding` 和 `embedding → linear` 两处各插了一层。所以本篇的核心问题是：

> **当一个 batch 里的请求各带不同的 LoRA、各带几张图片时，"一个模型、一份权重、一串 token"的假设在哪里破了？[^q0] vLLM 用什么把它重新缝起来，代价是多少？[^q1]**

这两问的答案：

- **multi-LoRA** 靠两件事：一是**一个 kernel 处理全部 adapter**——token 不按 adapter 物理重排，只是先算出一份"按 adapter 分好组的行号名单"，每个 adapter 的计算单元照名单去 gather（按索引取）自己的行；二是**槽位静态预分配 + 两层 LRU**——GPU 上按 `max_loras × max_lora_rank` 一次买断一排空槽，adapter 权重在磁盘 → CPU → GPU 槽位之间用两级 LRU 换入换出。
- **多模态**靠三件事：encoder（ViT 等）**单独跑、单独算预算**，输出按图片哈希做**短期缓存**；prompt 里的图片位置先放普通占位 token，查表得到"形状对但值错"的 embedding，再用一张**布尔掩码**把 encoder 输出盖上去。
- 两者都要**隔离 prefix cache**：往 KV 块哈希里多加一个键（adapter 名 / 图片哈希 + 偏移），否则不同 adapter、不同图片会错误地复用同一份 KV。
- **代价**：multi-LoRA 花的是显存（静态买断）与 kernel launch 次数，不是 FLOPs；多模态花的主要是图片占位 token 的 KV（比 encoder 输出大约 20 倍、且伴随请求全程），encoder 输出本身既小又短命。

两种扩展之前还有一层逐请求的输入变化，比它们常见得多：每个 `/v1/chat/completions` 请求带着自己的对话轮次、自己的工具定义、自己的 `tool_choice` 和模板开关，这些在进引擎之前就要被 chat template 压成一串 token id。它不打破上面任何一个假设——它产出的正是那串 token——但模板与模型不配，是线上"模型答非所问、工具从来不被调用、生成停不下来"最常见的原因。

## 一、总览：假设在哪里破了

### 1. 本篇的主线：一个带 adapter 和图片的请求，多走了哪几步

本篇先看不破坏假设的那一层：chat template 把对话和工具定义压成一串 token id（第二章）。再看打破假设的两种扩展：multi-LoRA 让同一个 batch 的每一行乘不同的权重（第三章），多模态让一部分 embedding 不再来自查表（第四章）。最后把两种扩展叠在一起，对照开销，并列出留给《硬件解耦》和《PD 分离》的问题（第五章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：先把请求压成 token id，再看打破假设的两种扩展，最后把两者叠在一起
flowchart TB
    C2["<b>从 messages 到 token id（第二章）</b><br/>• 渲染流水线：HTTP 请求到 EngineCoreRequest<br/>• chat template、content format 与工具定义<br/>• 模板与模型不配时的故障"]
    EXT["<b>打破假设的两种扩展（第三、四章）</b><br/>• multi-LoRA（第三章）<br/>◦ 同 batch 异构 adapter 的 kernel<br/>◦ 槽位与 LRU、显存账<br/>◦ 映射进入调度与 KV、CUDA graph<br/>• 多模态（第四章）<br/>◦ processor 复用与缓存、占位符与 embedding 合并<br/>◦ encoder 的独立执行、预算与缓存<br/>◦ 多模态 prefix cache、显存账"]
    C5["<b>两个扩展叠加（第五章）</b><br/>• LoRA + 多模态<br/>• 留给《硬件解耦》与《PD 分离》的问题<br/>• 两个扩展的开销对照"]
    C2 -->|"token id 备好，同一个 batch 每行乘不同权重"| EXT
    EXT -->|"两种扩展同时打开"| C5
    classDef inp fill:#eef5ff,stroke:#5880b4;
    classDef ext fill:#fff8e1,stroke:#f9a825;
    classDef out fill:#eff9f4,stroke:#4b9477;
    class C2 inp;
    class EXT ext;
    class C5 out;
```

**说明**：

- **从 messages 到 token id**（[第二章](#二从-messages-到-token-idchat-template-与工具定义)）：渲染发生在引擎之外的 API 进程里，产出的正是前八篇假设的那串 token，所以它不破坏假设；但它决定了前缀能不能命中，也决定了模型能不能看懂工具格式。
- **multi-LoRA**（[第三章](#三multi-lora同一个-batch每一行乘不同的权重)）：打破假设 ①，batch 内每行 token 还要乘它自己 adapter 的 `B·A`；块哈希要加 adapter 名，代价是启动时买断的显存。
- **多模态**（[第四章](#四多模态一部分-embedding-不是查表得来的)）：打破假设 ②，一部分位置的 embedding 来自 encoder，encoder 有自己的预算和缓存；块哈希要加图片哈希，图片贵的是它占的 KV。
- **两个扩展叠加**（[第五章](#五两个扩展叠加以及它们留给硬件抽象与-pd-分离的问题)）：两种扩展同时打开时怎样组合，两者的开销形态正好相反；还有几处要留给《硬件解耦》和《PD 分离》处理。

三个假设破在三处，也在三处被缝回去。把这些缝补点按请求经过的顺序排一遍，和前八篇的链路完全重合，只是在三个固定位置各插了一层：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：一个带 adapter 和图片的请求在原有链路上多走的三步
flowchart TB
    IN["<b>请求带进来什么（第二章第 1 节）</b><br/>• messages、工具定义、模板开关<br/>• 一个 adapter 名<br/>• 几张图片或一段视频"] --> REND["<b>先压成一串 token id（第二章）</b><br/>• chat template 把对话与工具定义渲染成 prompt<br/>• 图片位置先放普通占位 token<br/>• 这一步不破坏任何假设，但模板与模型不配是最常见的线上故障"]
    REND --> SCH["<b>调度：多了两种预算（第三章第 5 节、第四章第 3 节）</b><br/>• 一步内不同 adapter 的个数有上限，超了的请求推迟<br/>• encoder 另有一份计算预算和一块短期缓存<br/>• 分块不能把一张图切开"]
    SCH --> HASH["<b>缝补一：块哈希多加一个键（第三、四章）</b><br/>• 加 adapter 名；加（图片哈希，块内偏移）<br/>• 否则同一串 token 在不同 adapter、不同图片下会错误复用 KV"]
    HASH --> EMB["<b>缝补二：embedding 之后盖一层（第四章第 2 节）</b><br/>• 占位 token 查表得到「形状对、值错」的向量<br/>• 再按一张布尔掩码把 encoder 的输出散射进去"]
    EMB --> LIN["<b>缝补三：线性层旁边加一项（第三章第 2 节）</b><br/>• token 不按 adapter 物理重排，只按分好组的行号名单去取<br/>• 每个 LoRA 层多两次 kernel"]
    LIN --> KV["<b>写进 KV，之后与普通请求无区别</b><br/>• 两种扩展的代价形态相反：一个花显存，一个花 KV<br/>• 对照见第五章第 4 节"]
    classDef inp fill:#eef5ff,stroke:#5880b4;
    classDef patch fill:#fff8e1,stroke:#f9a825;
    classDef out fill:#eff9f4,stroke:#4b9477;
    class IN,REND,SCH inp;
    class HASH,EMB,LIN patch;
    class KV out;
```

**说明**：

- **请求带进来什么**（[第二章第 1 节](#1-每个请求带进来什么)）：这一篇的全部变化都来自请求自己带的东西，所以它们是**请求级**的——同一个 batch 里每行都可能不同，不能靠启动参数一次定下。
- **先压成一串 token id**（[第二章](#二从-messages-到-token-idchat-template-与工具定义)）：渲染发生在引擎之外的 API 进程里，产出的正是前八篇假设的那串 token，所以它不破坏假设；但它决定了前缀能不能命中，也决定了模型能不能看懂工具格式。
- **调度多了两种预算**（[第三章第 5 节](#5-请求到-adapter-的映射如何进入调度与-kv)、[第四章第 3 节](#3-encoder-的独立执行与预算)）：原来只有一种预算（token），现在多了「活跃 adapter 数」和「encoder 计算量」两道闸，所以[《Scheduler》](/scheduler-batch-and-fairness.html)里「预算够但调不进来」又多了两个原因。
- **缝补一：块哈希多加一个键**（[第三章第 5 节](#5-请求到-adapter-的映射如何进入调度与-kv)、[第四章第 5 节](#5-多模态-prefix-cache哈希与复用条件)）：三个假设里最危险的是第三个——它破了不会报错，只会算出错的结果，所以这一处是正确性问题而不是性能问题。
- **缝补二：embedding 之后盖一层**（[第四章第 2 节](#2-多模态-token-与占位符如何进入-prompt)）：占位 token 照常查表，查出来的值是错的但形状是对的，再被掩码覆盖——「浪费一次查表」是为了让后面的 kernel 不必知道有多模态这件事。
- **缝补三：线性层旁边加一项**（[第三章第 2 节](#2-同-batch-异构-adapter-的-kernel)）：关键是**不重排 token**——重排要搬数据，按行号名单取不用搬；代价是每层多两次 kernel 发射，这在 decode 里不便宜（见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的第一刀）。
- **之后与普通请求无区别**（[第五章第 4 节](#4-两个扩展的开销对照)）：两种扩展的代价形态正好相反——adapter 是启动时买断的显存，图片是伴随请求全程的 KV。

### 2. 输入变化带进来的几个新对象：谁创建、活在哪一侧、活多久、谁能看见

这两种扩展总共只新增了几样东西，但它们的寿命从「一步」到「整个实例」横跨四个量级。这张表是本篇后面所有显存账的基础：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 本篇章节 |
|---|---|---|---|---|---|
| 渲染后的 prompt（含工具定义） | API 进程里的 chat template | CPU 侧，随请求进引擎 | 整个请求 | 引擎只看到渲染结果，看不到原始 messages | 第二章 |
| adapter 权重的 GPU 槽位 | 启动时按上限一次性买断，空着也占 | 每张卡的显存 | **整个实例**（槽位固定，里面的内容按最久未用换出） | 同一步里用这个 adapter 的请求 | 第三章第 3、4 节 |
| adapter 权重的 CPU 副本 | 第一次加载时放进来，另一层最久未用淘汰 | 主机内存 | 比槽位里的内容长 | 换入时拷进 GPU 槽位 | 第三章第 3 节 |
| 这一步的「token → adapter」行号名单 | 每步按 batch 组成现算 | CPU 侧算好，拷到显存 | **一步** | 只有 LoRA 的 kernel | 第三章第 2 节 |
| 图片经处理器得到的张量 | API 进程里的输入处理，按内容缓存 | 主机内存 | 比单个请求长：同一张图再来可直接复用 | 随请求首次调度下发给 Worker | 第四章第 1 节 |
| encoder 的输出 | Worker 在 prefill 前跑 encoder 得到，由 EngineCore 侧按图片哈希记账 | 张量在显存，账在 CPU 侧 | **很短**：这张图的占位 token 全部 prefill 完就可释放 | 本实例的请求可按哈希共用同一份 | 第四章第 4 节 |
| 标记哪些位置要被覆盖的布尔掩码 | 每步现算 | 显存 | **一步** | 只有散射那一步 | 第四章第 2 节 |
| 块哈希里多出来的那个键 | 块写满时随哈希一起算 | CPU 侧，在块的元数据里 | 跟着块 | 只有调度器——Worker 不知道隔离这件事 | 第三、四章 |

Table: 输入变化带进来的新对象及其生命周期

**说明**：

1. **adapter 的显存是启动时买断的，图片的显存是跟着请求走的**——所以 multi-LoRA 的容量规划在启动参数里做完，多模态的容量规划必须按负载估算；
2. **encoder 输出是全篇最短命的对象**，它只需要活到被盖进 embedding，真正长期占着显存的是那些图片占位 token 的 KV（第四章第 6 节会算这笔账）。

### 3. 三个隐含假设

| 假设 | 它在哪里被依赖 | 谁打破它 |
|---|---|---|
| **① batch 内所有 token 乘同一份权重** | `Linear` 层一次 GEMM 处理整个 `[num_tokens, hidden]`；CUDA graph 按 batch 形状录图 | multi-LoRA：每行 token 还要额外乘它自己的 `B·A` |
| **② 输入是 token id 序列，embedding 是查表** | `embed_input_ids(input_ids)`；调度器只数 token | 多模态：一部分位置的 embedding 来自 encoder；encoder 有自己的预算 |
| **③ 相同的 token 前缀 ⇒ 相同的 KV** | prefix cache 的链式哈希只看 token id | 两者都打破：同一串 token 在不同 adapter 下 KV 不同；同一串 `<image>` 占位符对应不同图片时 KV 不同 |

Table: 执行链路上的三个隐含假设与谁打破它

[《KV Cache》](/kv-cache-memory-core.html)讲 `hash_block_tokens()` 时留了一个 `extra_keys` 参数，说它"是隔离用的"——本篇就是它存在的理由。

### 4. 三种输入变化分别惊动了谁

| | 调度器（[《Scheduler》](/scheduler-batch-and-fairness.html)） | KV Cache（[《KV Cache》](/kv-cache-memory-core.html)） | Model Runner / 执行（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)） | 模型侧 |
|---|---|---|---|---|
| multi-LoRA | 一步内活跃 adapter 数 ≤ `max_loras`，超了的 waiting 请求跳过 | 块哈希加 `lora_name` | 每步算 token → adapter 的映射，交给 Punica kernel<br/>每个 LoRA 层多两次 kernel<br/>CUDA graph 按"有无 LoRA / 几个 LoRA"分别录 | 模型声明 `SupportsLoRA`；线性层被 `*WithLoRA` 包一层 |
| 多模态 | 多一种预算（encoder compute budget）和一种缓存（encoder cache）<br/>chunk 边界不能切开一张图<br/>prefix cache 跳过了图但 encoder 没算过时 `num_new_tokens=0` | 块哈希加 `(mm_hash, 块内偏移)` | prefill 前先跑 encoder，输出按 hash 缓存；embedding 后把 encoder 输出按 `is_mm_embed` 掩码散射进去 | 模型声明 `SupportsMultiModal`，提供 `embed_multimodal()`；`MultiModalRegistry` 注册 processor |
| chat template 与工具定义 | 不惊动：只看渲染后的 token 数 | 不加新键；但渲染结果决定前缀能不能命中（工具定义渲染在 system 段里） | 不惊动 | `tokenizer_config.json` 里的 `chat_template`；它教给模型的工具调用格式要和 `--tool-call-parser` 配对 |

Table: 三种输入变化惊动的模块

最后一列的 `SupportsLoRA`、`SupportsMultiModal` 是 vLLM 模型类的**能力声明**：模型类实现这些接口协议（Protocol），引擎在加载时检查，据此启用对应路径——声明了 `SupportsLoRA`，加载器才会把它的线性层替换成带 LoRA 分支的 `*WithLoRA` 包装层；声明了 `SupportsMultiModal` 并在 `MultiModalRegistry` 里登记了输入处理器，引擎才会为它跑 encoder、合并 embedding。本篇只用到这两种声明的效果；能力声明与模型注册的完整机制见[《模型适配》](/model-adaptation-architecture.html)。

### 5. 回到前面的例子

**回到前面的例子**（Llama-3-70B、8×H100、TP=8、2050 token prompt、生成 300 token，每 token KV 320 KB、每卡 40 KB）。本篇会给它加两样东西：

- **8 个 rank-16 的 LoRA 槽位**：静态显存约 **1.44 GB / 卡**——相当于每卡 36K token 的 KV，或者 15 个这样的请求；每步多 1120 次 kernel launch；
- **把 2000 token 的 system prompt 换成一张图**：LLaVA 类 336×336 → 576 个 token，Qwen2-VL 类 1024×1024 → 1369 个 token（37×37）。encoder 输出 9–22 MB，但这些 token 的 KV 是 184–438 MB——**图片贵的不是 encoder 输出，是它占的 KV**。

### 6. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 从 messages 到 token id | 渲染流水线：从 HTTP 请求到 `EngineCoreRequest`<br/>chat template 从哪来、content format<br/>实例：两轮对话加一个工具的渲染结果<br/>模板与模型不配时的五种故障 |
| 三 | multi-LoRA | 一段回顾<br/>同 batch 异构 adapter 的 Triton kernel<br/>槽位与 LRU<br/>显存账<br/>映射如何进入调度与执行<br/>动态加载<br/>CUDA graph<br/>量化 + LoRA |
| 四 | 多模态 | 输入处理流水线与 processor 缓存<br/>占位符与 embedding 合并<br/>encoder 的独立执行与预算<br/>EncoderCacheManager<br/>多模态 prefix cache<br/>显存账<br/>视频与音频 |
| 五 | 叠加与向后 | LoRA + 多模态<br/>留给硬件抽象（12）的问题<br/>放回 PD 分离（08）的问题<br/>两个扩展的开销对照 |
| 六 | 本文小结 |  |
| 七 | 自测 | 6 道题 |

Table: 本文的章节安排

## 二、从 messages 到 token id：chat template 与工具定义

> **一个 `/v1/chat/completions` 请求带着对话、工具定义和图片进门，它是怎么变成引擎看到的那串 token id 的？[^q2] 模板和模型不配时会坏在哪里？[^q3]**

前八篇说"API Server 把请求变成 token id"时一笔带过。这一步全在 API Server 进程里，引擎侧（Scheduler、KV Cache、Worker）从头到尾只看到 `prompt_token_ids`；可模型能不能读懂这串 token，取决于它是不是按训练时的格式拼出来的。

### 1. 每个请求带进来什么

和 LoRA、图片一样，下面这些都是**请求自己的**，同一个 batch 里的请求可以各不相同：

| 请求字段 | 它影响什么 | 默认值（v0.27.1） |
|---|---|---|
| `messages` | 对话轮次：system / user / assistant / tool，assistant 轮里可以带历史 `tool_calls` | —— |
| `tools` | 工具定义（函数名、描述、参数的 JSON schema），由模板渲染进 prompt | 无 |
| `tool_choice` | `none` / `auto` / `required` / 点名某个函数；决定输出侧是否解析、是否加约束（[《输出在变》](/output-changes-sampling-and-structured-output.html)） | 没有 `tools` 时 `none`，有 `tools` 时 `auto` |
| `add_generation_prompt` | 是否在 prompt 末尾补上"助手轮开头"的标记 | `true` |
| `continue_final_message` | 让最后一条 assistant 消息保持开放，模型接着写（预填回答开头）；与上一项互斥 | `false` |
| `chat_template_kwargs` | 传给模板的额外变量，如 Qwen3 的 `enable_thinking` | 与 `--default-chat-template-kwargs` 合并，请求优先 |
| `reasoning_effort` | 设了且没显式给 `enable_thinking` 时，换算成 `enable_thinking = (reasoning_effort != "none")` | 无 |
| `chat_template` | 请求自带模板；只有服务端开了 `--trust-request-chat-template` 才接受，否则直接 400 | 无 |
| `add_special_tokens` | 是否在模板之外再加 BOS 等特殊 token；模板通常已经写了 BOS，所以默认不加 | `false` |

Table: chat 请求里影响渲染的字段

这些字段的默认值都在 `ChatCompletionRequest`（`vllm/entrypoints/openai/chat_completion/protocol.py`）里，`build_chat_params()` 把其中和模板有关的几项收进一个 `ChatParams`（`vllm/renderers/params.py`）。

### 2. 渲染流水线：从 HTTP 请求到 `EngineCoreRequest`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一个 chat 请求在 API Server 进程里从 JSON 变成 EngineCoreRequest
flowchart TB
  subgraph api["API Server 进程"]
    direction TB
    req["<b>ChatCompletionRequest</b><br/>• messages、tools、tool_choice<br/>• chat_template_kwargs、图片 URL"]
    chk["<b>OnlineRenderer.render_chat()</b><br/>• 校验 tool_choice 与启动参数<br/>• tools → tool_dicts<br/>• 拒绝未受信任的请求级模板"]
    parse["<b>parse_chat_messages()</b><br/>• messages → ConversationMessage<br/>• 图片收进 mm_data，留下占位标记<br/>• 历史 tool_calls 的 arguments 转成 dict"]
    tmpl["<b>safe_apply_chat_template()</b><br/>• resolve_chat_template() 选模板<br/>• Jinja 渲染出 prompt 文本<br/>• add_generation_prompt 补上助手轮开头"]
    tok["<b>tokenize_prompts_async()</b><br/>• 文本 → token id<br/>• add_special_tokens=False"]
    mm["<b>_process_multimodal()</b><br/>• HF processor：一个占位 → N 个<br/>• 产出 PlaceholderRange（第四章）"]
    adj["<b>Parser.adjust_request()</b><br/>按 tool_choice 写入结构化输出约束（《输出在变》）"]
    ip["<b>InputProcessor.process_inputs()</b><br/>• 合并 generation_config 的停止 token<br/>• 组装 mm_features"]
    req --> chk --> parse --> tmpl --> tok --> mm --> adj --> ip
  end
  ip -- "EngineCoreRequest（ZMQ）" --> core["<b>EngineCore 进程</b><br/>Scheduler 只看到 prompt_token_ids"]
```

**说明**（文件都在 v0.27.1 的 `vllm/` 下）：

1. **入口与校验。** `OpenAIServingChat._create_chat_completion()`（`entrypoints/openai/chat_completion/serving.py`）调 `render_chat_request()`，后者把活交给 `OnlineRenderer.render_chat()`（`renderers/online_renderer.py`）。这里先拦掉启动参数不支持的请求：`tool_choice="auto"` 要求服务端同时开了 `--enable-auto-tool-choice` 和 `--tool-call-parser`，`required` 或点名函数要求有 tool parser，否则直接返回错误；`tools` 被 `model_dump()` 成普通 dict（`tool_choice="none"` 且开了 `--exclude-tools-when-tool-choice-none` 时置空，模板里就不会出现工具定义）；请求自带的 `chat_template` 在 `validate_chat_template()` 里被拒，除非开了 `--trust-request-chat-template`。
2. **解析消息。** `OnlineRenderer.preprocess_chat()` → `HfRenderer.render_messages()`（`renderers/hf.py`）→ `parse_chat_messages()`（`entrypoints/chat_utils.py`）。OpenAI 格式的消息被整理成模板认识的 `ConversationMessage`：图片、音频这类内容块交给 `MultiModalItemTracker` 收进 `mm_data`，原位置留一个占位标记（下一节）；`_postprocess_messages()` 把历史 assistant 轮里 `tool_calls[].function.arguments` 从 JSON **字符串**解析成 **dict**——OpenAI 协议里它是字符串，而 HF 的工具模板约定它是对象，模板会再用 `tojson` 把它写回文本。
3. **套模板。** `safe_apply_chat_template()`（`renderers/hf.py`）先用 `resolve_chat_template()` 选出模板，再调 `tokenizer.apply_chat_template(conversation, tools=..., chat_template=..., add_generation_prompt=..., **kwargs)`。HF tokenizer 默认先渲染出**文本**，下一步再分词（Mistral tokenizer 和 `--enable-prompt-embeds` 例外，直接出 token id）。`resolve_chat_template_kwargs()` 会过滤 kwargs：只留下模板里真正引用的变量和 HF `apply_chat_template` 的标准参数——给一个不认识 `enable_thinking` 的模板传这个开关，它被**静默丢掉**，不报错。
4. **分词。** `BaseRenderer.tokenize_prompts_async()`（`renderers/base.py`）把文本切成 token id。chat 请求的 `add_special_tokens` 默认 `false`：模板自己已经写了 BOS 之类的开头，再加一次就是两个 BOS。
5. **多模态展开。** `process_for_engine_async()` → `_process_tokens()` → `_process_multimodal()`：有图时调模型的 `BaseMultiModalProcessor.apply()`，把模板写下的一个占位换成 N 个、记下 `PlaceholderRange`——这是第四章第 1 节的流水线，它接在模板之后。
6. **按工具设置改写请求。** 回到 `preprocess_chat()`，如果配了 tool / reasoning parser 且 `tool_choice` 不是 `none`，`Parser.adjust_request()` 有机会改写请求本身：`required` 或点名函数会被写成一个结构化输出约束，Hermes parser 还会把 `skip_special_tokens` 置为 `False`。这些改写影响的是输出，[《输出在变》第六章](/output-changes-sampling-and-structured-output.html)再展开。
7. **进引擎。** 回到 `_create_chat_completion()`：`to_sampling_params()` 生成 `SamplingParams`，`engine_client.generate()` → `AsyncLLM.add_request()`（`v1/engine/async_llm.py`）→ `InputProcessor.process_inputs()`（`v1/engine/input_processor.py`）组装 `EngineCoreRequest`。这里有一处和模板直接相关：`SamplingParams.update_from_generation_config()` 把 tokenizer 的 `eos_token_id` 和模型 `generation_config.json` 里的 `eos_token_id`（可以是一个列表）并成停止集合——模板用哪个 token 结束一轮，这个 token 就必须在集合里。组装好的 `EngineCoreRequest` 由 `AsyncMPClient.add_request_async()`（`v1/engine/core_client.py`）经 ZMQ 发往 EngineCore 进程；`generate()` 这个协程则留在 API Server 里，等这个请求的输出回来（[《输出在变》第六章第 1 节](/output-changes-sampling-and-structured-output.html#1-解析在哪个进程里跑由哪些参数打开)）。

到第 7 步为止都在 API Server 进程里，用的是 CPU；`--api-server-count` 加的就是这一段的并行度（[《鸟瞰 vLLM》的进程视图](/vllm-request-lifecycle-overview.html#三进程视图谁在什么进程里如何交互)）。

### 3. chat template 从哪来：content format 与图片占位

**chat template** 是一段 Jinja 模板，随模型权重一起发布，写在 `tokenizer_config.json` 的 `chat_template` 字段（或单独的 `chat_template.jinja`；多模态模型的 processor 还可以有自己的 `chat_template.json`）。它规定了这个模型训练时见过的对话格式：轮次用什么特殊 token 包起来、工具定义写在哪里、工具结果以什么角色回来、助手轮从哪里开始。vLLM 不解释这些格式，只负责找到模板、喂进去、拿回文本。

**模板从哪来。** `resolve_chat_template()` 按四级优先级找：

1. `--chat-template` 指定的文件路径或模板文本；
2. 请求里没有 `tools` 时，`AutoProcessor` 的模板（多模态模型的 processor 模板）；
3. `AutoTokenizer` 的模板，即 `tokenizer_config.json` 里那份；
4. vLLM 为少数没发模板的模型准备的兜底文件（`get_chat_template_fallback_path()`）。

四级都没有，`safe_apply_chat_template()` 抛 `ChatTemplateResolutionError`——transformers 4.44 起不再有"默认模板"。注意第 2 级的条件：带工具的请求跳过 processor 模板。以 Qwen2.5-VL-7B-Instruct 为例，它的 processor 模板（`chat_template.json`）里没有任何工具相关的分支，带 `tools` 的请求如果用它，工具定义就进不了 prompt。

**content format。** OpenAI 协议里一条消息的 `content` 既可以是字符串，也可以是内容块列表 `[{"type": "text", ...}, {"type": "image_url", ...}]`；模板对这两种写法的期待不同。`resolve_chat_template_content_format()` 在 `--chat-template-content-format auto`（默认）时解析模板的 Jinja 语法树（`_detect_content_format()`）：模板里有遍历 `message['content']` 各个元素的循环，判为 `openai`，否则判为 `string`。判定结果决定 `parse_chat_messages()` 怎么处理图片：

| | `string`（如 Qwen2.5-7B-Instruct 的模板） | `openai`（如 Qwen2.5-VL-7B-Instruct 的 processor 模板） |
|---|---|---|
| 交给模板的 `content` | 一个字符串 | 内容块列表，图片位置保留一个 `{"type": "image"}` |
| 图片占位由谁写 | vLLM：`MultiModalItemTracker.add()` 取模型类的 `get_placeholder_str()`，`_get_full_multimodal_text_prompt()` 把缺的占位按 `\n` 拼在文本**前面** | 模板：循环到图片块时写下 <code>&lt;&#124;vision_start&#124;&gt;&lt;&#124;image_pad&#124;&gt;&lt;&#124;vision_end&#124;&gt;</code> |
| 一张图在 prompt 文本里是 | <code>&lt;&#124;vision_start&#124;&gt;&lt;&#124;image_pad&#124;&gt;&lt;&#124;vision_end&#124;&gt;</code> 加换行，再接用户文字 | 同样一串，位置跟内容块的顺序一致 |

Table: 两种 content format 下图片占位的写入方式

Qwen2.5-VL 的 `get_placeholder_str("image", i)`（`model_executor/models/qwen2_5_vl.py`）返回的就是 `<|vision_start|><|image_pad|><|vision_end|>`——所以两条路写下的文本相同，区别只在位置：`string` 格式默认把图片集中放到文字前面（开了 `interleave_mm_strings` 才按原顺序交错），`openai` 格式由模板按内容块顺序摆。这时 prompt 里只有**一个** `<|image_pad|>`；分词之后、第 2 节的第 5 步里，Qwen2-VL 的处理器才按这张图的分辨率把它换成 N 个（1024×1024 → 1369 个），这正是第四章第 2 节"先占位、再覆盖"里那段占位区间的来历。

### 4. 实例：两轮对话加一个工具，渲染出来是什么

用 Qwen2.5-7B-Instruct（`tokenizer_config.json` 里的模板，`string` 格式）。请求带一个工具 `get_weather`，对话已经走过一轮完整的工具调用，现在是第二个问题：

```json title="请求体（节选）"
{
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "查询城市当前气温",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}],
  "messages": [
    {"role": "user", "content": "深圳现在多少度？"},
    {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
      "function": {"name": "get_weather", "arguments": "{\"city\": \"深圳\"}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 26}"},
    {"role": "assistant", "content": "深圳现在 26°C。"},
    {"role": "user", "content": "那广州呢？"}
  ]
}
```

套上模板（`add_generation_prompt=true`）得到的 prompt 文本是：

```text title="Qwen2.5-7B-Instruct 模板渲染出的 prompt"
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "查询城市当前气温", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
深圳现在多少度？<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "get_weather", "arguments": {"city": "深圳"}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"temp_c": 26}
</tool_response><|im_end|>
<|im_start|>assistant
深圳现在 26°C。<|im_end|>
<|im_start|>user
那广州呢？<|im_end|>
<|im_start|>assistant

```

用这个模型的 tokenizer 切开是 **232 个 token**。逐段对照请求：

1. **系统段与工具定义。** 请求里没有 system 消息，模板补上默认的一句；因为有 `tools`，模板把每个工具 `tojson` 成一行放进 `<tools></tools>`，再写一段格式说明，教模型用 `<tool_call>` 包一个 `{"name": …, "arguments": …}` 的 JSON 来调用——**这段说明就是模型的工具调用格式**，输出侧的 `hermes` parser 认的正是它（[《输出在变》第六章](/output-changes-sampling-and-structured-output.html)）。同一段对话不带 `tools` 渲染只有 100 个 token：工具定义和说明占了 132 个，而且放在 prompt 的最前面。
2. **轮次标记。** `<|im_start|>`（id 151644）和 `<|im_end|>`（151645）在词表里是单个**特殊 token**，各轮次靠它们分隔；最后一行 `<|im_start|>assistant\n` 是 `add_generation_prompt` 补的，切成 `[151644, 77091, 198]` 三个 token，模型从这里开始写。
3. **历史工具调用。** 第一轮助手的 `tool_calls` 被模板写回成 `<tool_call>…</tool_call>` 文本，`arguments` 是第 2 节第 2 步解析出来的 dict 再 `tojson`；工具结果没有专门的角色，模板把它包成 `<tool_response>` 放进一个 user 轮。`<tool_call>`（151657）、`</tool_call>`（151658）是词表里的单个 token，但**不是**特殊 token——这一点在输出侧决定 `skip_special_tokens` 会不会把它们删掉。
4. **停止。** 这个模型的 tokenizer `eos_token` 是 `<|im_end|>`，`generation_config.json` 的 `eos_token_id` 是 `[151645, 151643]`；第 7 步把两者并进停止集合，所以模型写完一轮、吐出 `<|im_end|>` 时生成停止，这个 token 本身不进输出文本。

两件和前面篇目有关的事：

- **工具定义是前缀的一部分。** 132 个 token 的工具段在 system 里、在所有对话之前，`tools` 列表相同（顺序、描述逐字相同）的请求共享这段前缀，[《KV Cache》的 prefix cache](/kv-cache-memory-core.html#四prefix-cache命中怎么找谁先被驱逐) 能命中；只要改一个工具的描述或调换两个工具的顺序，块哈希从工具段开始就对不上，后面整段对话都要重算。
- **历史要"渲染得和生成时一样"才能复用。** [《KV Cache》](/kv-cache-memory-core.html)的 prefix cache 也缓存生成阶段写满的块。上一轮助手输出的 token 在下一轮会被模板从 `messages` **重新渲染**一次，两者逐 token 相同，上一轮的 KV 才能接着用。Qwen3 的模板是一个反例：它在重新渲染历史轮次时去掉上一个用户问题之前各轮的 `<think>…</think>` 推理内容，于是从那一轮起重新渲染的 token 与当时生成的不同，后面的块哈希都不命中。

排查这一段可以用 `vllm serve` 自带的 `POST /tokenize`，请求体同样接受 `messages`、`tools`、`add_generation_prompt`，加上 `"return_token_strs": true` 就返回渲染并分词后的 token id 和每个 token 的字符串。它走的是同一个 `OnlineRenderer.preprocess_chat()`，拿到的就是引擎会看到的那串。

### 5. 模板与模型不配时会怎样

> [!NOTE] Java 经验参照：契约不在代码里，在权重里
>
> 「渲染端用一种格式写、解析端用另一种格式读」是序列化里最常见的事故，平时靠把两端的 schema 放在同一个地方来防。这里的麻烦是**契约的一端不在代码里**：模型被训练成按某一种格式输出工具调用，这个格式写在训练数据里、固化在权重里，仓库里能看到的只有 `tokenizer_config.json` 的模板和启动时选的那个解析器。于是三者必须同时对上——模板教给模型的格式、模型实际学会的格式、解析器认的格式——而其中第二项既不能编译期检查也不能单测。失配的表现也不像反序列化那样抛异常，而是沉默地退化：工具从来不被调用、`tool_calls` 永远是空的、或者模型停不下来。唯一的办法是上线前用一个真实请求把渲染结果和解析结果都打出来看一眼。


**1、模板不渲染工具：请求成功，工具从不被调用。** 用 `--chat-template` 换上一份没有 `tools` 分支的模板（常见于手写的通用 ChatML 模板），vLLM 照样把 `tools` 传给 `apply_chat_template()`，模板不引用它，prompt 里就没有那 132 个 token 的工具段。模型不知道有工具，按普通问答作答；输出侧 parser 找不到 `<tool_call>`，`tool_calls` 为空，HTTP 200。没有报错是这类问题难查的原因——`/tokenize` 一看就知道工具段在不在。HF 上发布的模板不支持工具调用的模型，vLLM 在 `examples/tool_chat_template_*.jinja` 里备了一批（Hermes、Llama 3.1 / 3.2 JSON、Mistral、DeepSeek V3 等），用 `--chat-template` 指过去。

**2、轮次标记不是这个模型的：答非所问、续写下一轮、或者停不下来。** 把别的模型家族的模板套到 Qwen2.5 上，比如 Llama 3 的 `<|start_header_id|>` / `<|eot_id|>`：这些串在 Qwen2.5 的词表里不是单个 token，`<|eot_id|>` 被切成 `[27, 91, 68, 354, 842, 91, 29]` 七个普通 token（`<`、`|`、`e`、`ot`、`_id`、`|`、`>`）。模型看到的是一段从没见过的"文本"，轮次边界和"现在轮到你"的信号都没了；它结束一轮靠的 `<|im_end|>` 在上文里一次也没出现，不一定会吐出来，吐不出来就一直生成到 `max_tokens`。同一类问题的另一面是停止集合：模板用来结束一轮的 token 如果既不是 tokenizer 的 `eos_token`、也不在 `generation_config.json` 的 `eos_token_id` 里（或者服务端用了 `--generation-config vllm`，不加载这个文件），第 2 节第 7 步就不会把它放进停止集合，模型吐出它之后也照样往下写。

**3、`add_generation_prompt=false`：模型替用户接着说。** prompt 停在用户轮的 `<|im_end|>\n` 上，没有 `<|im_start|>assistant\n`。模型下一个 token 要自己决定"现在是谁在说话"，可能先补出 `<|im_start|>assistant`，也可能接着写一个新的 user 轮。这个字段默认是 `true`，出问题的通常是直接调 `/v1/completions`、自己拼 prompt 又漏了助手轮开头的客户端。想预填回答开头时用 `continue_final_message=true`：最后一条 assistant 消息不闭合，模型从它的末尾接着写。

**4、思考开关传错地方：推理模型不按预期思考。** Qwen3 的模板认 `enable_thinking`：为 `false` 时在助手轮开头直接写上一段空的 `<think>\n\n</think>\n\n`，模型跳过思考。这个开关只能经 `chat_template_kwargs`（或 `--default-chat-template-kwargs`、`reasoning_effort`）进模板；传给一个不引用这个变量的模板，会在第 2 节第 3 步被静默过滤，请求照常成功。它还会影响输出：prompt 末尾已经出现 `</think>`，API Server 据此判定"推理已结束"，结构化输出从第一个 token 就生效（[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html)、第六章第 3 节）。

**5、工具格式和输出 parser 不配：模型调了工具，客户端收不到。** 模板教给模型的调用格式，必须是 `--tool-call-parser` 认的格式。Qwen2.5 的模板教的是 `<tool_call>` 包 JSON，对应 `hermes`；配成 `llama3_json`，parser 在构造时找不到它要的 `<|python_tag|>` token，每个 chat 请求都失败。更隐蔽的是格式对了一半：模型偶尔不包 `<tool_call>`、直接输出一段 JSON，`hermes` 不认，这段 JSON 就作为 `content` 原样返回。这一段在输出侧，[《输出在变》第六章](/output-changes-sampling-and-structured-output.html)展开。

## 三、multi-LoRA：同一个 batch，每一行乘不同的权重

> LoRA 训练侧的原理与选参见算法地图的[《LoRA 专题》](/lora-for-sft-from-low-rank-hypothesis-to-serving.html)；其[《工程：adapter 文件、合并、多 LoRA 服务与参考模型》](/lora-in-production-adapters-merging-multi-lora-and-serving.html)算了 multi-LoRA 与合并模型两种服务方案的账，本文讲 kernel 与调度。

### 1. 一段回顾

LoRA 把权重更新约束为低秩：`W' = W + (α/r)·B·A`，`A ∈ ℝ^{r×in}`，`B ∈ ℝ^{out×r}`，`r ≪ min(in, out)`。训练完可以把 `B·A` 合并进 `W`，推理时零开销——**但 serving 不能合并**：合并后一份 `W'` 只服务一个 adapter，服务 8 个 adapter 就要 8 份 70B 权重。所以 serving 必须保持 unmerged（不合并）形式：

$$ y = Wx + \frac{\alpha}{r}\, B(Ax) $$

等号右边两部分的待遇不同：第一项 `Wx` 是**基座 GEMM，整个 batch 共享同一份 W**；第二项是 **LoRA 路径**，先用 `A` 把 `in` 维压到 `r` 维（这一步叫 **shrink**），再用 `B` 从 `r` 维展回 `out` 维（叫 **expand**）——而 `A`、`B` 要**按行**选：x 的每一行 token 属于哪个请求、请求挂了哪个 adapter，就用哪个 adapter 的 `A`、`B`。

LoRA 路径的 FLOPs 是 `2·r·(in + out)` 对比基座的 `2·in·out`，`r=16`、`hidden=8192` 时约 0.2%——计算上几乎免费。**问题从来不在 FLOPs，而在"每一行选自己的 A、B"这件事怎么在一个 kernel 里做**，以及这些 A、B 放哪里、怎么换。

### 2. 同 batch 异构 adapter 的 kernel

**问题**：一个 batch 里有 6 行 token，第 0、1、5 行要乘客服 adapter 的 A、B，第 2 行要乘代码 adapter 的，第 3、4 行不用 LoRA。GPU 上一次矩阵乘默认是"所有行乘同一个矩阵"，怎么让不同的行乘不同的矩阵？

**两条走不通的路**：一是按 adapter 把 batch 切开、逐个做小 GEMM——8 个 adapter 就是 8 次 launch，每次只处理几行，decode 阶段本来就是 launch-bound（一步的时间被上千次 kernel 启动的固定开销而不是计算量决定，见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)），这条路走不通；二是先把 token 按 adapter **物理重排**成连续的几段再算——每层都要重排一次 x 再把 y 排回去，搬数据的开销比 LoRA 本身的计算还大。

**Punica 的直觉**（`vllm/lora/punica_wrapper/punica_gpu.py` 的文件头引用了论文 *Punica: Multi-Tenant LoRA Serving*）用一个类比来说：一个班的学生按座位坐着**不动**（x 的行不动），老师手里有一张**按小组分好的点名单**（排序后的行号数组），第 1 组的老师照名单去找第 0、1、5 号座位的学生，第 2 组的老师去找第 2 号座位的——学生不换座位，换的只是老师看名单的那一段。落到 GPU 上：**一次 launch 处理全部 adapter**，kernel 的 grid（一次 launch 里所有计算单元的排列）多开一维遍历 adapter，每个 program（grid 里的一个计算单元）只看自己 adapter 那一段名单，按名单里的行号从原始 x 里 **gather**（按索引取行）自己要算的几行，乘自己 adapter 的权重块，再把结果按同样的行号加回 y。x 和 y 从头到尾都没有被重排。

下图就是这个 6 token 例子（`max_loras=3`，所以 grid 第三维有 `max_loras + 1 = 4` 格）：上半是 x 的 6 行及其归属，中间是"点名单"——按槽位排好的行号数组，下半是 4 个 program 各自照名单去 gather 哪些行：

![multi-LoRA kernel 的 gather：token 不动，按排序后的行号名单分组取行](/img/in-post/request-shapes-multi-lora-and-multimodal-lora-gather.svg)

**"点名单"是怎么来的**：每个 token 先有一个"槽位号"（`token_lora_mapping`，无 LoRA 记 −1）；对它做一次**稳定排序**（`torch.sort(stable=True)`），得到的**下标**就是按槽位分好组的行号名单（−1 的排在最前）；再做一次 `torch.unique(return_counts=True)`，得到"有哪些槽位、每个槽位几行"，前缀和一下就知道每组在名单里从第几行开始。这些就是 kernel 需要的**五张元数据张量**，由 `LoRAKernelMeta`（`vllm/lora/ops/triton_ops/lora_kernel_metadata.py`）维护、`prepare_tensors()` 每步填一次。每张表回答一个问题：

| 张量 | 回答的问题 | 例子里的值 |
|---|---|---|
| `token_lora_mapping` `[tokens]` | 第 i 行 token 用哪个槽位？（−1 = 无 LoRA） | `[1, 1, 2, -1, -1, 1]` |
| `token_indices_sorted_by_lora_ids` `[tokens]` | 点名单本身：按槽位分组后的原始行号 | `[3, 4 │ 0, 1, 5 │ 2]` |
| `active_lora_ids` `[max_loras + 1]` | 名单里第 k 组是哪个槽位？（尾部空位填 −1） | `[-1, 1, 2, -1]` |
| `num_tokens_per_lora` `[max_loras + 1]` | 第 k 组有几行？ | `[2, 3, 1, 0]` |
| `lora_token_start_loc` `[max_loras + 2]` | 第 k 组从名单第几行开始？（前缀和） | `[0, 2, 5, 6, …]` |

Table: LoRA kernel 的点名单张量

```python title="LoRAKernelMeta dataclass"
@dataclass
class LoRAKernelMeta:
    token_lora_mapping: torch.Tensor              # [tokens]，每个 token 的 adapter 槽位，-1 表示无 LoRA
    token_indices_sorted_by_lora_ids: torch.Tensor  # 按槽位排序后的 token 下标
    active_lora_ids: torch.Tensor                 # [max_loras + 1]，本步活跃的槽位，尾部 -1
    num_tokens_per_lora: torch.Tensor             # 每个活跃槽位有多少 token
    lora_token_start_loc: torch.Tensor            # 每个槽位在排序数组里的起点（前缀和）
```

**"槽位号"又是怎么来的**：这条链上其实有三种编号，名字都带 `lora`，很容易混。请求带来的是 adapter 的全局 id；GPU 上 adapter 权重按**槽位**堆放，kernel 只认槽位；kernel 内部还有一个 grid 下标。

| 编号 | 谁产生 | 取值范围 | 无 LoRA 时 | 在哪里被用到 |
|---|---|---|---|---|
| `lora_int_id`（adapter 全局 id） | 用户 / API 注册时在 `LoRARequest` 里指定（`vllm/lora/request.py`），必须 > 0 且全局唯一 | 正整数 | `0` | `InputBatch.request_lora_mapping[req_index]`（`vllm/v1/worker/gpu_input_batch.py`）、`LoRAMapping.index_mapping / prompt_mapping`（`vllm/lora/layers/utils.py`）；`LoRAModelManager.lora_index_to_id` 的**值** |
| 槽位下标（`lora_index_to_id` 的下标；kernel 里的 `lora_id`） | `LoRAModelManager.activate_adapter()` 找第一个空槽时分配；`convert_mapping()`（`vllm/lora/punica_wrapper/utils.py`）按 `lora_index_to_id` 把 `lora_int_id` 反查成它 | `0 … max_loras − 1` | `−1` | `token_lora_mapping`、`active_lora_ids`；`lora_a_stacked[slot]` / `lora_b_stacked[slot]` 的第 0 维 |
| `lora_idx`（grid 第三维下标） | kernel 内 `tl.program_id(axis=2)` | `0 … max_loras`（共 `max_loras + 1` 格） | 该格 `active_lora_ids[lora_idx] == −1` 时整个 program 直接 `return` | 只在 kernel 里，用来读 `active_lora_ids` / `num_tokens_per_lora` / `lora_token_start_loc` 的第 `lora_idx` 项 |

Table: LoRA 链上的三种编号

**请求认 `lora_int_id`，显存认槽位，kernel 的 program 认自己在 grid 里的格号，再用格号查出槽位**。例子里 `lora_idx=1` 这一格查到槽位 1，于是它去 `lora_token_start_loc[1]=2` 开始的名单里取 3 行（第 0、1、5 行），乘 `lora_a_stacked[1]`；`lora_idx=0` 和 `lora_idx=3` 查到 −1，整格退出。

有了名单，剩下的就是两次普通的小矩阵乘。vLLM v0.27.1 的实现是两个 Triton kernel（`vllm/lora/ops/triton_ops/`）：

| kernel | 做什么 | 形状 |
|---|---|---|
| `_lora_shrink_kernel`（`lora_shrink_op.py`） | `buffer[slice] += x @ A[slice, lora_id]ᵀ · scale` | `x: [tokens, in]` → `buffer: [num_slices, tokens, r]`，**fp32** |
| `_lora_expand_kernel`（`lora_expand_op.py`） | `y[:, offset:offset+out_slice] += buffer[slice] @ B[slice, lora_id]ᵀ` | `buffer` → 加回基座输出 `y: [tokens, out]` |

Table: LoRA 的两个 Triton kernel

结果：y 第 0、1、5 行 `+= B₁·(A₁·x)`，第 2 行 `+= B₂·(A₂·x)`，第 3、4 行只有基座输出。

{% include anim.html name="request-shapes-multi-lora-and-multimodal-lora-kernel-steps" title="multi-LoRA kernel 从点名单到 shrink、expand 的逐步演示（6 个 token、max_loras = 3）" %}

对应到 kernel 源码里的关键几行（`_lora_shrink_kernel`；不想看代码的读者可以跳过这段，前面的图已经是全部原理）：

```python title="_lora_shrink_kernel 的关键几行"
slice_id = tl.program_id(axis=1)
lora_idx = tl.program_id(axis=2)                       # grid 的第三维遍历活跃 adapter
lora_id = tl.load(lora_ids + lora_idx)
if lora_id == -1:
    return                                             # 没有 LoRA 的那组 token：整个 program 直接退出
lora_m_size = tl.load(num_tokens_per_lora + lora_idx)  # 这个 adapter 有几行
cta_m_offset = pid_m * BLOCK_M
if cta_m_offset >= lora_m_size:
    return                                             # 超出这个 adapter 的行数：早退
lora_m_indices_start = tl.load(lora_token_start_loc + lora_idx)
ram = tl.load(token_indices_sorted_by_lora_ids + lora_m_indices_start + cta_m_offset + tl.arange(0, BLOCK_M) % cta_m_len)
                                                       # 这个 CTA（= program）要处理的原始行号（gather）
```

于是一次 launch、grid 大小 `[M/BLOCK_M × N/BLOCK_N × SPLIT_K, num_slices, max_loras + 1]`（第一维是普通分块 GEMM 的 tile 编号，第二维是切片，第三维就是上面的 `lora_idx`；`max_loras + 1` 是默认值，开 `specialize_active_lora` 后改取本步 `token_lora_mapping` 里不同值的个数（−1 也算一个），再向上取到 CUDA graph 的捕获档位（2 的幂与 `max_loras + 1`），例子里 3 个值取到 4，见第 7 节），每个 program 用 `ram` 从原始 `x` 里 gather 自己那几行——**不需要真的把 token 按 adapter 重排**，只是按排序后的索引读。`SLICE_NUM` 维度让 QKV、gate/up 这种合并的投影（`MergedQKVParallelLinearWithLoRA`、`MergedColumnParallelLinearWithLoRA`）一次 launch 处理多个切片。

调用链：`BaseLinearLayerWithLoRA.apply()`（`vllm/lora/layers/base_linear.py`）→ 基座 `quant_method.apply()` 出 `output` → `punica_wrapper.add_lora_linear(output, x, lora_a_stacked, lora_b_stacked, ...)`（`PunicaWrapperGPU`）→ 分配 fp32 `buffer [num_slices, tokens, r]` → `add_shrink()` → `add_expand()`。**每个带 LoRA 的线性层每步多两次 kernel launch 加一块 fp32 中间缓冲**——第 4 节算账时会回到这里。

`LoRAMapping.is_prefill` 这个字段在 CUDA 上被忽略（`LoRAModelRunnerMixin._set_active_loras()` 注释："On cuda platforms we use the same kernels for prefill and decode"）——早期 Punica 区分 SGMV（Segmented Gather Matrix-Vector，分段聚合矩阵-向量乘，prefill 按段）和 BGMV（Batched Gather Matrix-Vector，批量聚合矩阵-向量乘，decode 按行）两套 kernel，v0.27.1 的 Triton 实现统一了。

### 3. 槽位与 LRU：adapter 在 GPU 和 CPU 之间怎么换

> [!NOTE] Java 经验参照：一次买断的槽位，不是按需增长的池
>
> 「GPU 上一排槽位 + CPU 上一层缓存 + 最久未用淘汰」这套结构，对着连接池加二级缓存的经验大体读得通，但有两处要改口。第一，**容量是一次买断的**：槽位数和每个槽位的大小在启动时由参数定下，哪怕线上只用到一个 adapter，其余槽位的显存也一直占着——对象池可以先小后大、按需增长，这里不能，因为显存要在启动 profile 时一并算进 KV 池的扣除项。第二，**换入的代价是一次拷贝而不是一次构造**：淘汰一个 adapter 不会释放槽位，只是把另一份权重从主机内存拷进同一块显存；所以命中率低时的表现不是「变慢一点」，而是每步多出一次 PCIe 传输，并且这段时间 GPU 在等。规划的办法也因此不同：对象池看 QPS 和持有时间，这里直接数「同时在线的 adapter 有几个」，让它不超过槽位数。


上一节的 kernel 假定"每个活跃 adapter 的 A、B 已经在 GPU 上、按槽位堆好"。这些槽位怎么来、adapter 怎么进出，可以这么理解：**GPU 上一开始就按 `max_loras` 个空槽把显存买断，adapter 权重在"磁盘 → CPU 内存 → GPU 槽位"两级楼梯上换入换出，每级各有一个 LRU；GPU 层被淘汰只是把槽位让出来（权重还在 CPU 层），CPU 层被淘汰才是真正丢掉。**

`BaseLinearLayerWithLoRA.create_lora_weights()` 在模型加载时为每个 LoRA 层一次性分配：

```python title="create_lora_weights()：按 max_loras 预分配槽位"
self.lora_a_stacked = tuple(torch.zeros(max_loras, 1, lora_a_out_size, self.input_size, dtype=lora_dtype, device=device)
                            for _ in range(self.n_slices))
self.lora_b_stacked = tuple(torch.zeros(max_loras, 1, lora_b_out_size, max_lora_rank, dtype=lora_dtype, device=device)
                            for _ in range(self.n_slices))
```

第 0 维是**槽位**（`max_loras` 个），第 2/3 维按 `max_lora_rank` 分配——一个 rank-8 的 adapter 也占一个 rank-16 的槽，多出的部分是零。`set_lora(index, lora_a, lora_b)` 把一个 adapter 的权重 `copy_` 进槽位 `index`（TP 下先 `slice_lora_a/b` 切出本卡的分片），`reset_lora(index)` 清零。

槽位由 `LoRAModelManager`（`vllm/lora/model_manager.py`）分配，它维护两层缓存，外加一张"槽位 → adapter id"的对照表：

| 层 | 容器 | 容量 | 存什么 |
|---|---|---|---|
| CPU 层 | `_registered_adapters: AdapterLRUCache[LoRAModel]` | `max_cpu_loras` | 已从磁盘加载的 adapter（`LoRAModel` 对象，权重张量在主机内存） |
| GPU 层 | `_active_adapters: AdapterLRUCache[None]` | `max_loras` | 已 `copy_` 进 GPU 槽位的 adapter（只记 id，权重就在 `*_stacked` 里） |
| 对照表 | `lora_index_to_id: list[Optional[int]]` | 长度 `max_loras` | 槽位号 → `lora_int_id`，`None` 表示空槽 |

Table: LoRAModelManager 的两层缓存

`activate_adapter(lora_id)`：找第一个空槽（`lora_index_to_id` 里的 `None`），遍历 `self.modules` 里每个 LoRA 层调用 `set_lora()`——**激活一个 adapter = 对每一层做一次 H2D（host-to-device，CPU 内存 → 显存）拷贝**。`LRUCacheLoRAModelManager.activate_adapter()` 在槽满时先 `_active_adapters.remove_oldest()`，其 `_on_remove` 回调把 `lora_index_to_id` 里对应的一格置为 `None`。两层缓存的 LRU 序在每次访问时 `touch()`，`pin_adapter()` 可以把某个 adapter 钉在两层里不被淘汰。

Worker 侧是 `LRUCacheWorkerLoRAManager`（`vllm/lora/worker_manager.py`）：`_apply_adapters(lora_requests)` 先检查本步请求的不同 adapter 数 ≤ `lora_slots`（超了直接 `RuntimeError`——但调度器保证了不会超，见第 5 节），然后对每个 `add_adapter()`：不在 CPU 缓存里就 `_load_adapter()`——用 `PEFTHelper.from_local_dir()`（`vllm/lora/peft_helper.py`）读 `adapter_config.json` 并 `validate_legal()`（rank 不能超过 `max_lora_rank`），`LoRAModel.from_local_checkpoint()`（`vllm/lora/lora_model.py`）读 safetensors；CPU 缓存满则 `remove_oldest_adapter()`；最后 `activate_adapter()`。源码注释特意说明先加载再淘汰是为了"确保新 adapter 有效后再驱逐旧的"，代价是 CPU 侧短暂超过 `max_cpu_loras`。

把两层 LRU 放在一起看一段请求流（`max_loras=2`、`max_cpu_loras=3`，四个 adapter a/b/c/d），可以看清"哪一步读磁盘、哪一步只做 H2D、哪一步两层都要淘汰"（CPU LRU 一列左边最旧、右边最新）：

| 步 | 本步 adapter | 发生了什么 | GPU 槽位 [0] | GPU 槽位 [1] | CPU LRU | 代价 |
|---|---|---|---|---|---|---|
| 1 | a | 磁盘 → CPU 加载 a；`activate` → 槽 0 | a | – | `[a]` | 读盘 + H2D |
| 2 | b | 磁盘 → CPU 加载 b；`activate` → 槽 1 | a | b | `[a b]` | 读盘 + H2D |
| 3 | a, b | 两层都命中，只 `touch()` | a | b | `[a b]` | 零拷贝 |
| 4 | c | 磁盘 → CPU 加载 c；GPU 满：`remove_oldest` = a（槽 0 置空），c 逐层 H2D `copy_` 进槽 0 | **c** | b | `[a b c]` | 读盘 + H2D |
| 5 | a | CPU 命中，不读磁盘；GPU 满：淘汰 b（槽 1），a 重新 H2D 进槽 1 | c | **a** | `[b c a]` | 只 H2D |
| 6 | d | CPU 满（3）：先加载 d 再淘汰最旧的 b；GPU 淘汰 c，d 进槽 0 | **d** | a | `[c a d]` | 读盘 + H2D |

Table: 两层 LRU 下一段请求流的换入换出

读磁盘：步 1、2、4、6；只 H2D：步 5；零拷贝：步 3。GPU 层的淘汰只是把槽位标成空（旧权重到下一个 adapter 换入这个槽时才清零），adapter 仍留在 CPU 层（步 4 的 a 在步 5 免去了磁盘读）；CPU 层的淘汰才真正丢弃权重。第 6 节会说明这些加载都发生在 `execute_model` 里、整个 batch 同步等待。

{% include anim.html name="request-shapes-multi-lora-and-multimodal-lora-lru-steps" title="adapter 在磁盘、CPU 层与 GPU 槽位之间换入换出的逐步演示（max_loras = 2、max_cpu_loras = 3）" %}

**说明**：

- 每一行是一步结束时的状态；上表步 4、5、6 各拆成两行：步 4、5 先淘汰再换入，步 6 先加载再淘汰；
- 上表步 5 是第 5–7 行：CPU 层全程是 a、b、c 三个 `LoRAModel`，只有 LRU 序变了，所以不用读磁盘；
- `remove_oldest()` 改的是两本账：`_active_adapters` 去掉 b，`lora_index_to_id[1]` 变成 `None`，槽 1 里的 A(b)、B(b) 原样留着；
- `set_lora(1, …)` 对 a 覆盖到的每个 LoRA 层先 `reset_lora(1)` 清零，再把 a 的 A、B 拷进第 0 维下标为 1 的那一块，张量本身不重新分配；a 没有权重的层只 `reset_lora(1)`，图里没有画。

每一步的映射由 `LoRAModelRunnerMixin.set_active_loras()`（`vllm/v1/worker/lora_model_runner_mixin.py`）驱动：`InputBatch.make_lora_inputs()` 从 `request_lora_mapping[req_index]` 展开出 `token_lora_mapping`（每个调度 token 一个）和 `prompt_lora_mapping`（每个采样位置一个，给 `LogitsProcessorWithLoRA` 用），打包成 `LoRAMapping` → `set_active_adapters()` → `LoRAModelManager._set_adapter_mapping()` → `punica_wrapper.update_metadata()` → `LoRAKernelMeta.prepare_tensors()`。注意这条链上有一次**编号换算**：`InputBatch` 与 `LoRAMapping` 里放的是 adapter 的 `lora_int_id`（0 表示无 LoRA），到 `punica_wrapper/utils.py` 的 `convert_mapping()` 才按 `lora_index_to_id` 反查成**槽位下标**（−1 表示无 LoRA）——kernel 只认槽位（就是第 2 节那张三种编号对照表的第一行到第二行）。

### 4. 显存账：`max_loras` × `max_lora_rank` 买了什么

**回到前面的例子**：Llama-3-70B、TP=8、`max_loras=8`、`max_lora_rank=16`、adapter 覆盖 q/k/v/o/gate/up/down 七个投影。逐层算每张卡上一个槽位的参数量（默认 `fully_sharded_loras=False`：列并行层 A 不切、B 按输出切；行并行层 A 按输入切、B 不切）：

| 模块 | 基座形状（in → out） | 本卡 A（`r × in`） | 本卡 B（`out × r`） | 合计 |
|---|---|---|---|---|
| q_proj（列并行） | 8192 → 8192 | 16 × 8192 = 131072 | (8192/8) × 16 = 16384 | 147456 |
| k_proj（列并行） | 8192 → 1024 | 131072 | (1024/8) × 16 = 2048 | 133120 |
| v_proj（列并行） | 8192 → 1024 | 131072 | 2048 | 133120 |
| o_proj（行并行） | 8192 → 8192 | 16 × (8192/8) = 16384 | 8192 × 16 = 131072 | 147456 |
| gate_proj（列并行） | 8192 → 28672 | 131072 | (28672/8) × 16 = 57344 | 188416 |
| up_proj（列并行） | 8192 → 28672 | 131072 | 57344 | 188416 |
| down_proj（行并行） | 28672 → 8192 | 16 × (28672/8) = 57344 | 131072 | 188416 |
| **每层每槽每卡** | | | | **≈ 1.13 M 参数** |

Table: 一个 LoRA 槽位每层每卡的参数量

80 层 → 90 M 参数 → bf16 **≈ 180 MB / 槽 / 卡**；8 个槽 **≈ 1.44 GB / 卡**，在 `create_lora_weights()` 时一次性 `torch.zeros` 出来，无论实际加载了几个 adapter、实际 rank 是多少。对比：这 1.44 GB 等于每卡 36K token 的 KV（40 KB/token），或者 **15 个前面例子的请求**（2350 token 各 94 MB/卡）。`max_lora_rank` 从 16 提到 64，这个数字乘 4。

再看 CPU 侧：一个完整的 rank-16 adapter（不切分）约 207 M 参数、414 MB bf16；`max_cpu_loras` 默认等于 `max_loras`，即 8 × 414 MB ≈ 3.3 GB 主机内存，**每个 worker 进程各一份**（TP=8 就是 8 份，每份存的是切分前的完整权重再切）。

| 项 | 量 | 说明 |
|---|---|---|
| 额外 FLOPs | 每 token 每层 `2 × 16 × (8192 + 8192) × 2`（q、o）+ … ≈ 基座的 0.2% | 忽略 |
| 额外 kernel | 7 个模块 × 2（shrink + expand）× 80 层 = **1120 次 / 步** | 与[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)"一步上千 kernel"同量级，**必须进 CUDA graph** |
| fp32 中间缓冲 | `[num_slices, tokens, r]`，每层 `torch.empty` 一次 | batch=64 decode 时每层 `3 × 64 × 16 × 4 B = 12 KB`，忽略；prefill 2050 token 时 393 KB |
| 元数据 | 每步一次 `sort` + `unique` + 若干 H2D | CPU-GPU 同步点，微秒级 |

Table: multi-LoRA 的计算与 launch 开销

结论：**multi-LoRA 的代价是显存（静态、按 `max_loras × max_lora_rank` 买断）和 launch 次数，不是 FLOPs。**

### 5. 请求到 adapter 的映射如何进入调度与 KV

请求带的是一个 `LoRARequest`（`vllm/lora/request.py`：`lora_name`、`lora_int_id`、`lora_path`，`lora_int_id` 必须 > 0 且全局唯一）。它在三个地方被消费：

**调度器**（`Scheduler.schedule()`，`vllm/v1/core/sched/scheduler.py`）：先收集本步 running 请求的 `scheduled_loras` 集合并 `assert len(scheduled_loras) <= max_loras`；遍历 waiting 队列时，若某请求的 adapter 不在集合里且集合已满，**跳过这个请求**（`step_skipped_waiting.prepend_request`）继续看下一个。这是本篇里 multi-LoRA 对调度公平性唯一但真实的影响：`max_loras` 成了一种新的准入约束，一个冷门 adapter 的请求可能在 8 个热门 adapter 的持续流量下长时间等不到槽位——FCFS 在这里被打破了，而且没有 aging 机制。

**KV Cache**：`_gen_lora_extra_hash_keys()`（`vllm/v1/core/kv_cache_utils.py`）把 `lora_request.lora_name` 加进每个块的 `extra_keys`。同一段 system prompt 在两个 adapter 下会得到两条完全不同的哈希链、两份物理块——[《KV Cache》](/kv-cache-memory-core.html)算的"125 块全部命中"只在**同一个 adapter** 的请求之间成立。这是正确性要求：不同 adapter 的 K、V 投影本来就不同。

**InputBatch**（`vllm/v1/worker/gpu_input_batch.py`）：`add_request()` 时把 `lora_int_id` 记进 `request_lora_mapping[req_index]`，`lora_id_to_lora_request` 保留请求对象供 worker 加载。

### 6. 动态加载

启动时可以用 `--lora-modules` 预注册，但生产里更常见的是运行时加载：

- **HTTP API**：`POST /v1/load_lora_adapter` / `POST /v1/unload_lora_adapter`（`vllm/entrypoints/openai/models/serving.py` → `load_lora_adapter()` / `unload_lora_adapter()`），需要 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`；
- **按名字解析**：`LoRAResolver`（`vllm/lora/resolver.py`）插件机制，请求里带一个未注册的 `model` 名时由 resolver 去对象存储或本地目录找 adapter，`VLLM_LORA_RESOLVER_CACHE_DIR` 指定缓存目录；
- **原地替换**：`LoRARequest.load_inplace=True` 强制重新加载同 id 的 adapter（`LRUCacheWorkerLoRAManager.add_adapter()` 里先 `remove_adapter` 再 `add`）。

"加载"在 worker 上是懒的：API 只是注册了 `LoRARequest`，真正的磁盘读取、切分、H2D 拷贝发生在**第一个使用它的请求被调度的那一步**（`_apply_adapters()`）。这意味着一个新 adapter 的第一个请求会在 `execute_model` 里同步等待磁盘 I/O——414 MB 的 safetensors 从本地 NVMe 读大约几十到几百毫秒，从网络存储可能秒级，而且**这段时间整个 batch 都在等**。热门 adapter 常驻、冷门 adapter 预热，是运维层面必须做的事。

### 7. 对 CUDA graph 的影响

[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)说 CUDA graph 要求"图内 kernel 序列和形状固定"。LoRA 路径的 1120 个 kernel 只在有 LoRA 请求时才存在——于是"有没有 LoRA"成了图的一个维度。`BatchDescriptor`（`vllm/forward_context.py`）因此多了两个字段：`has_lora: bool` 和 `num_active_loras: int`。`CudagraphDispatcher._get_lora_cases()`（`vllm/v1/cudagraph_dispatcher.py`）决定录几套图：

| 配置 | 录的图 | 说明 |
|---|---|---|
| 没开 LoRA | `[0]` | 一套 |
| `cudagraph_specialize_lora=True`（默认） | `[0, max_loras + 1]`，即"无 LoRA"和"有 LoRA"各一套 | **图的数量翻倍**，捕获时间与显存也翻倍 |
| 再开 `specialize_active_lora=True` | `[0] + 2 的幂次直到 max_loras + [max_loras + 1]` | `get_captured_lora_counts()`；kernel grid 的第三维按本步不同槽位值的个数（−1 也算）向上取到最近的捕获档位，少跑空 program |
| `cudagraph_specialize_lora=False` | 只录 `[max_loras + 1]` | 无 LoRA 的 batch 也走带 LoRA 路径的图，kernel 靠 `lora_id == -1` 早退 |

Table: 有无 LoRA 时录的 CUDA graph

默认选择是多录一套图，换来"纯基座请求不付 LoRA 的 launch 成本"。`_lora_shrink_kernel` 开头那个 `if lora_id == -1: return` 是让同一张图能安全跑在"部分请求无 LoRA"的 batch 上的保证——grid 默认按 `max_loras + 1` 开，没用到的 adapter 维度整片早退。

### 8. 量化模型 + LoRA

基座量化不影响 LoRA 路径：`BaseLinearLayerWithLoRA._apply_sync()` 先调 `self._get_quant_method().apply(self.base_layer, x, bias)` 得到基座输出——这里的 `quant_method` 可以是 FP8、GPTQ、AWQ 任何一种——再把 `lora_dtype`（默认跟基座 dtype，量化基座时通常是 bf16）精度的 `B·A·x` 加上去。**LoRA 权重本身不量化**，所以第 4 节的显存账在 W4A16 基座上不变，只是相对占比更高（基座每卡从 17.6 GB 降到约 4.4 GB，8 个槽位的 1.44 GB 就成了显眼的一块）。

两处延伸：MoE 模型的 expert 权重也可以挂 LoRA（`FusedMoEWithLoRA`、`fused_moe_lora_op.py`，`enable_mixed_moe_lora_format` / `enable_moe_shared_loras` 控制格式）；多模态模型的视觉塔与 connector 也可以挂（`enable_tower_connector_lora`，`LoRAMappingType.TOWER / CONNECTOR`），第五章会回到它。

## 四、多模态：一部分 embedding 不是查表得来的

### 1. 输入处理流水线：HF processor 的复用与缓存

文本请求在第二章的渲染流水线里走到 tokenize 就结束了；多模态请求在那之后还要把图片变成像素张量、算出它会占多少 token、把占位符（placeholder：在 prompt 里替图片"占座"的 N 个特殊 token，N = 这张图会变成多少个 embedding）展开进 prompt——chat template 只写下了**一个**占位标记（[第二章第 3 节](#3-chat-template-从哪来content-format-与图片占位)），这里把它换成 N 个。一张图从进门到变成 KV 的完整路径跨了三个进程，两级缓存（processor cache、encoder cache）分别落在前两个进程的边界上：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：一张图从进门到变成 KV 的路径：API server 进程做输入处理与 processor cache，EngineCore 管 encoder cache，Worker 编码
flowchart TB
  subgraph api["API server 进程：输入处理（第 1 节）"]
    img["<b>图片 + 文本 prompt</b><br/>MultiModalHasher 对原始像素算 mm_hash"] --> pcache{"processor cache 命中?"}
    pcache -- "未命中" --> hf["<b>HF processor</b><br/>resize / 切 patch → pixel_values"]
    pcache -- "命中" --> nodata["<b>不重复传张量</b><br/>• data = None<br/>• 张量不再过 IPC"]
    hf --> ph["<b>PromptReplacement</b><br/>image → N 个 image_token，产出 PlaceholderRange"]
    nodata --> ph
  end
  ph -- "MultiModalFeatureSpec<br/>(mm_hash, mm_position, data)" --> ecm
  subgraph eng["EngineCore 进程：Scheduler（第 3、4 节）"]
    ecm["<b>EncoderCacheManager</b><br/>• check_and_update_cache / can_allocate<br/>• 扣 encoder_compute_budget"] --> so["<b>SchedulerOutput</b><br/>scheduled_encoder_inputs / free_encoder_mm_hashes"]
  end
  subgraph wk["Worker 进程：GPUModelRunner.execute_model（第 2、3 节）"]
    so --> enc["<b>_execute_mm_encoder()</b><br/>• ViT embed_multimodal()<br/>• 先于 decoder 单独跑<br/>• 输出写入 encoder_cache#91;mm_hash#93;（普通 dict，显存）"]
    so --> emb["<b>embed_input_ids()</b><br/>占位 token 查表：形状对、值错"]
    enc --> merge["<b>_gather_mm_embeddings()</b><br/>is_mm_embed 掩码就地覆盖"]
    emb --> merge
    merge --> dec["decoder forward → KV Cache"]
  end
  classDef cache fill:#fff3cd,stroke:#b8860b;
  classDef gpu fill:#e3f2fd,stroke:#1565c0;
  class pcache,enc cache;
  class emb,merge,dec gpu;
```

vLLM 把第一段（输入处理）放在 `vllm/multimodal/processing/`，由 `MultiModalRegistry`（`vllm/multimodal/registry.py`）按模型类找到对应的 `BaseMultiModalProcessor`（`processing/processor.py`）。它的 `apply()` docstring 概括了三步：

1. 对 prompt 文本和多模态数据一起调用 HF processor，得到 token ids 和处理后的张量（pixel_values 等）
2. 在 token ids 里找到并更新占位序列：占位 token 的数量 = encoder 输出的 feature 数
3. 从处理后的 token ids 里提取占位符位置信息

第 1 步**复用 Hugging Face 的 processor**（`_call_hf_processor()`）——图片 resize、归一化、切 patch 的逻辑不重写。第 2 步用 `PromptReplacement` / `PromptInsertion` 描述"把 prompt 里的 `<image>` 换成 N 个 `<image_token>`"，N 由模型的 `get_mm_max_tokens_per_item()` 或实际输出决定。第 3 步产出 `PlaceholderRange`（`vllm/multimodal/inputs.py`）：

```python title="PlaceholderRange dataclass"
@dataclass(frozen=True)
class PlaceholderRange:
    offset: int                          # 占位符在 prompt 中的起点
    length: int                          # 占位符长度
    is_embed: torch.Tensor | None = None # 可选掩码：length 个位置里哪些真的要填 encoder 输出
                                         # （有的模型在图像 token 之间夹换行等文本 token）
```

一张图最终在请求里是一个 `MultiModalFeatureSpec`：`data`（处理后的张量，缓存命中时为 `None` 以省掉 IPC）、`modality`、`identifier`（用于 encoder cache 的哈希）、`mm_position`（上面的 `PlaceholderRange`）、`mm_hash`（用于 processor cache 的哈希）。

**哈希**由 `MultiModalHasher.hash_kwargs()`（`vllm/multimodal/hasher.py`）算，默认 blake3（`mm_hasher_algorithm`，FIPS 环境可换 sha256/sha512），对**原始输入**（PIL 图像的 mode + 像素数组、或带 `io_config` 的原始字节）而不是处理后的张量哈希——所以同一张图以不同 URL 传两次会命中，同一张图 resize 过再传不会。`identifier` 在 `InputProcessor._get_mm_identifier()`（`vllm/v1/engine/input_processor.py`）里生成：默认等于 `mm_hash`，开了 `enable_tower_connector_lora` 时前缀 `lora_name:`，因为此时 encoder 输出依赖 adapter。

**processor cache**（`vllm/multimodal/cache.py`）解决的是"同一张图反复出现，HF processor 不要反复跑、张量不要反复过 IPC"：`mm_processor_cache_gb` 默认 4 GiB，`mm_processor_cache_type` 默认 `lru`（API 进程与引擎进程各一份镜像 LRU：`MultiModalProcessorSenderCache` / `MultiModalReceiverCache`）或 `shm`（`ShmObjectStoreSenderCache` / `ShmObjectStoreReceiverCache`，单写者共享内存环形缓冲，`mm_shm_cache_max_object_size_mb` 限制单对象大小）。文档特别提醒它的总占用是 `mm_processor_cache_gb × (api_server_count + data_parallel_size)`——CPU 内存，不是显存，但多进程部署时容易被忘掉。`_cached_apply_hf_processor()` 先算哈希、查缓存，只把未命中的项送进 HF processor，再 `_merge_mm_kwargs()` 合回来。

### 2. 多模态 token 与占位符如何进入 prompt

**问题**：decoder 的输入必须是一条 `[num_tokens, hidden]` 的 embedding 矩阵，文本 token 的那几行查 embedding 表就有了，可图片那几行的 embedding 是 ViT 算出来的，怎么把两种来源拼到一条矩阵里？

**直觉**：不拼，而是**先占位、再覆盖**。prompt 里图片所在的位置先塞上 `length` 个普通的占位 token（模型专用的 image token id，重复 N 次）——它们和文本一样走查表，得到的向量**形状是对的、值是错的**；然后拿 encoder 的输出，用一张"哪些位置是图片"的布尔掩码，把这些行**就地盖掉**。这样 decoder 看到的仍是一条普通的 embedding 矩阵，调度器、KV 分块也仍然按普通 token 数。

到 model runner 时，多模态请求的 `prompt_token_ids` 已经是一串普通 token id，其中 `mm_position` 指向的区间填的是模型的 image token id（重复 `length` 次）。它们和文本 token 一起走 `embed_input_ids()`，得到一个"错误但形状正确"的 embedding；然后在正确的位置**覆盖**成 encoder 输出：

```python title="_merge_multimodal_embeddings：布尔掩码就地覆盖"
# vllm/model_executor/models/utils.py（简化）
def _merge_multimodal_embeddings(inputs_embeds, multimodal_embeddings, is_multimodal):
    mm_embeds_flat = _flatten_embeddings(multimodal_embeddings)
    inputs_embeds[is_multimodal] = mm_embeds_flat.to(inputs_embeds.dtype)   # 布尔掩码就地散射
    return inputs_embeds
```

这张掩码还要处理两种情况。一是**占位区间里可能夹着真文本**：有的模型在每行图像 token 之间插一个换行 token，它在 `PlaceholderRange` 的区间之内，却不该被覆盖——`is_embed` 就是区间内的一张细粒度掩码，标出哪些位置真的要填 encoder 输出。二是 **chunked prefill**（[《Scheduler》](/scheduler-batch-and-fairness.html)：一个长 prompt 分几步算，每步只算一个 chunk）**可以把一张图切在两个 chunk 里**：这一步只算图的前半，就只能取 encoder 输出的前半——而"前半"要在两个坐标系之间换算：prompt 位置坐标下的"占位区间第几个位置"，和 encoder 输出坐标下的"第几个 embedding"，两者因为夹着的文本 token 而错位。

具体地，`is_multimodal` 这张 `[total_num_scheduled_tokens]` 的布尔掩码由 `GPUModelRunner._gather_mm_embeddings()` 构造：遍历本步每个请求、找出与 `[num_computed_tokens, num_computed_tokens + num_scheduled_tokens)` 窗口重叠的 `mm_features`（`get_mm_features_in_window()`），对每个重叠的图计算本步覆盖的是它的第 `start_idx` 到 `end_idx` 个占位，只取 encoder 输出的对应片段（`pos_info.get_embeds_indices_in_range()` 处理 `is_embed` 掩码下的下标换算）。掩码在 CPU pinned 内存上填好再传 GPU，避免 D2H 同步。

**例子**：用一个 13 token 的 prompt 把这几层下标对齐。`PlaceholderRange` 给出占位区间（offset=2，length=9），`is_embed` 挖掉区间里夹着的文本 token（位置 6 是一个换行），encoder 一共输出 8 个 embedding e0..e7；chunk 窗口再把区间切成两半，每半只取 encoder 输出的对应片段：

![占位区间、is_embed 掩码、encoder 输出下标与两个 chunk 窗口的对齐](/img/in-post/request-shapes-multi-lora-and-multimodal-placeholder-align.svg)

最后一步就是 `inputs_embeds[is_mm_embed] = mm_embeds_flat`——盖掉查表得到的占位 embedding。

**说明**：

1. 位置 6 的换行虽然在占位区间内，但 `is_embed=0`，它保留查表 embedding，encoder 输出的下标也跳过它；
2. chunk 2 的 `start_idx=4` 是"encoder 输出的第 4 个"而不是"占位区间的第 5 个位置"——`get_embeds_indices_in_range()` 做的正是这两个坐标系之间的换算。

encoder 输出从 `self.encoder_cache[mm_hash]` 取——这是一个普通的 `dict[str, torch.Tensor]`，不是预分配的显存池。取不到会 `RuntimeError("Encoder cache miss")`，唯一的例外是 EAGLE 的 draft 多看了一个位置、读到了尚未编码的下一张图（调度器与 runner 用 `shift_computed_tokens=1` 表达这个偏移，见[《GPU 执行》的投机解码一章](/gpu-execution-kernels-and-graphs.html#六能不能少跑几轮模型-投机解码)）。

### 3. encoder 的独立执行与预算

可以这么理解：**encoder 是一道单独的菜，有自己的锅（每步的计算预算）和临时盘子（encoder cache）；菜做好先放盘子里，decoder 要用时从盘子里取；等这张图的占位区间 prefill 完、菜上桌了，盘子就可以收走**。

encoder（ViT / 音频编码器）不是 decoder forward 的一部分——它在 `execute_model` 里**先于** decoder 单独跑（`GPUModelRunner._execute_mm_encoder()`）：从 `scheduler_output.scheduled_encoder_inputs` 取出本步要编码的项，`group_and_batch_mm_kwargs()`（`vllm/v1/worker/utils.py`）按模态分组、同模态的项拼成一个 batch，调用模型的 `embed_multimodal(**kwargs)`（`SupportsMultiModal` 协议，`vllm/model_executor/models/interfaces.py`），输出按 `mm_hash` 写进 `self.encoder_cache`。视觉编码器可以有自己的 CUDA graph（`EncoderCudaGraphManager`，`vllm/v1/worker/encoder_cudagraph.py`）。TP 下有两种切法（`MultiModalConfig.mm_encoder_tp_mode`）："weights" 按 TP 切 ViT 权重（默认），"data" 每卡持有完整 ViT、把图片分给各卡（`run_dp_sharded_vision_model()`，`vllm/model_executor/models/vision.py`）——ViT 很小，切权重通信占比高，切数据往往更快。

既然 encoder 是单独的计算，调度器就得给它单独的预算。`MultiModalBudget`（`vllm/multimodal/encoder_budget.py`）在启动时算出两个数（`compute_mm_encoder_budget()`，`vllm/v1/core/encoder_cache_manager.py`）：

```python title="encoder 的两个预算数"
encoder_compute_budget = max(scheduler_config.max_num_encoder_input_tokens, max_tokens_per_mm_item)
encoder_cache_size     = max(scheduler_config.encoder_cache_size,            max_tokens_per_mm_item)
```

`SchedulerConfig.max_num_encoder_input_tokens` 和 `encoder_cache_size` 都不可配置，`__post_init__` 里直接等于 `max_num_batched_tokens`——即**每步 encoder 最多算 `max_num_batched_tokens` 个 embedding，encoder cache 最多存 `max_num_batched_tokens` 个 embedding**，如果单个项超过这个数则以单项为准。单位是"embedding 数"（`PlaceholderRange.get_num_embeds()`），不是像素也不是字节。

调度器在 `Scheduler.schedule()` 里对每个有 encoder 输入的请求调用 `_try_schedule_encoder_inputs()`，规则（照 docstring）：一个 encoder 项在本步被调度，当且仅当它的占位区间与本步要算的 token 区间重叠、它没在 encoder cache 里、远端 encoder cache（EC connector）也没有、compute budget 够、cache 有空间。四种失败各有处理：

| 情况 | 调度器怎么做 |
|---|---|
| budget 或 cache 不够，且图在本步窗口的后半 | `num_new_tokens = start_pos - num_computed_tokens`：**只算图前面的文本**，图留到下一步 |
| budget 或 cache 不够，但 prefix cache 已经把 `num_computed_tokens` 推到了图中间 | `num_new_tokens = 0`：这一步这个请求一个 token 也不算（源码注释解释了这个 prefix caching 造成的角落） |
| `disable_chunked_mm_input=True` 且窗口只覆盖图的一部分 | 回退到图之前，不切开图 |
| 请求被抢占 | 已扣的 encoder budget 加回去（`encoder_compute_budget += num_embeds_to_restore`） |

Table: encoder 输入的调度规则

encoder 用双向注意力，一张图必须整体编码（注释："the encoder usually uses bidirectional attention"）——所以 encoder 预算的粒度是"项"，与 decoder 的 token 预算不同：**一张 1300 token 的图，要么这一步全算，要么不算**。这是[《Scheduler》](/scheduler-batch-and-fairness.html)里 Token Budget 模型的第一个真正例外。

### 4. `EncoderCacheManager`：encoder 输出的分配与释放

接着上面的比喻：盘子（encoder 输出的显存）在 worker 进程里，就是 V1 的 `GPUModelRunner.encoder_cache` 那个普通 dict（非 MoE 的生成模型大多默认走 V2，那里是一个 `EncoderCache` 对象，释放时机相同）；但**哪个盘子有人在用、哪个盘子可以收、什么时候通知 worker 收**，这本账在调度器进程里，由 `EncoderCacheManager`（`vllm/v1/core/encoder_cache_manager.py`）记。它管的是**账**，不是显存本身，账本上只有四样东西：

| 字段 | 类型 | 含义 |
|---|---|---|
| `cache_size` / `num_free_slots` / `num_freeable_slots` | `int` | 总容量 / 空余 / 空余加可回收（`freeable` 里的总数），单位都是 **embedding 数** |
| `cached` | `dict[mm_hash → set[request_id]]` | 哪些请求正在引用这份 encoder 输出（引用数 > 0 不可驱逐） |
| `freeable` | `OrderedDict[mm_hash → num_embeds]` | 引用数已归零、可以被驱逐的，FIFO 先进先出 |
| `freed` | `list[mm_hash]` | 本步真正驱逐的，通过 `SchedulerOutput.free_encoder_mm_hashes` 通知 worker `pop` |

Table: EncoderCacheManager 的字段

一个 `mm_hash` 在这套账里的状态迁移如下（`freeable` 与 `cached` 之间可以来回，`freed` 之后 worker 才真正释放显存）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 330}}}%%
%% 图：EncoderCacheManager 里一个 mm_hash 的状态迁移：不在 cache → 本步调度 → cached → freeable → freed
flowchart TB
  none["<b>不在 cache</b><br/>（未编码，或已被 worker pop）"]
  none -- "can_allocate() 通过 → allocate()<br/>两个计数都扣，引用 +1" --> sched["<b>本步 scheduled_encoder_inputs</b><br/>worker _execute_mm_encoder() 写入 dict"]
  sched --> cached["<b>cached#91;mm_hash#93;</b><br/>• 值：引用它的 request_id 集合<br/>• 引用数 > 0，不可驱逐"]
  cached -- "另一请求 check_and_update_cache()<br/>命中：引用 +1，不再调度 encoder" --> cached
  cached -- "占位区间 prefill 完 /<br/>请求结束或被抢占<br/>free_encoder_input()，引用归零" --> freeable["<b>freeable（FIFO）</b><br/>可被驱逐，但输出仍在 dict 里"]
  freeable -- "新请求引用同一张图<br/>从 freeable 摘出，引用 +1" --> cached
  freeable -- "别的图 can_allocate() 空间不够<br/>从 FIFO 头部驱逐" --> freed["<b>freed 列表</b><br/>随 SchedulerOutput.<br/>free_encoder_mm_hashes 下发"]
  freed -- "本步 execute_model 开头<br/>encoder_cache.pop()" --> none
  classDef live fill:#e8f5e9,stroke:#2e7d32;
  classDef dying fill:#fff3cd,stroke:#b8860b;
  class sched,cached live;
  class freeable,freed dying;
```

生命周期：

1. `check_and_update_cache(request, i)`：图已在 cache 里（另一个请求算过，或本请求上一步算过）→ 加引用、从 `freeable` 摘出，**不再调度 encoder**。同一张图在两个请求里只编码一次；
2. `can_allocate(request, i, budget, already_scheduled)`：先看 compute budget，再看 `num_free_slots`；不够、但 `num_freeable_slots` 够，则从 `freeable` 头部（最早释放的）驱逐直到够，驱逐的 hash 记入 `freed`。"驱逐"只是记账，worker 在本步的 `execute_model` 开头才真正 `encoder_cache.pop()`；
3. `allocate(request, i)`：`num_free_slots` 与 `num_freeable_slots` 同扣，加引用；
4. `_free_encoder_inputs()`（调度器 `update_from_output()` 里，每步之后）：占位区间已经完全落在 `num_computed_tokens` 之前（开 EAGLE 时再多留 1 个 token 的 lookahead）→ `free_encoder_input()`，引用数归零则进 `freeable`。请求结束或被抢占 → `free(request)` 全部释放。

注意第 4 步：**一张图的 encoder 输出在它的占位区间 prefill 完之后就可以释放**——之后 decode 只依赖 KV，不再需要 encoder 输出。所以 encoder cache 的驻留时间是"从编码到该图 prefill 完"，通常只有几步；它更像一个跨 chunk、跨请求的短期缓冲，而不是 KV 那样伴随请求全程的状态。

![EncoderCacheManager 的账本在一次驱逐前后的变化](/img/in-post/request-shapes-encoder-cache-ledger.svg)

**说明**：

- 例子里每张图 576 个 embedding，`cache_size` 取 2048；A 正被 r1 引用，B、C 的引用集合已空，B 先进 `freeable`；
- `num_freeable_slots` 等于空余加上 `freeable` 里的总数（320 + 576 × 2 = 1472），所以驱逐 B 不改变它，只让 `num_free_slots` 从 320 变成 896；
- `allocate(D)` 同时从两个计数里各扣 576；
- 调度器一侧只改账，B 的张量要等 Worker 收到 `free_encoder_mm_hashes` 才从 `encoder_cache` 里 `pop`。

### 5. 多模态 prefix cache：哈希与复用条件

[《KV Cache》](/kv-cache-memory-core.html)的 `hash_block_tokens()` 只看 token id，而多模态请求里图片占位符的 token id 全是同一个 image token——两张不同的图会产生完全相同的 token 序列。`_gen_mm_extra_hash_keys()`（`vllm/v1/core/kv_cache_utils.py`）为每个与占位区间重叠的块加入 `(mm_feature.identifier, offset - start_token_idx)`：图的哈希，以及**图的起点相对块起点的偏移**（源码注释：确保同一张图出现在不同位置时块哈希不同）。

于是多模态下 prefix cache 的命中条件是：token 前缀相同 **且** 每个块里覆盖到的图相同 **且** 图在块内的位置相同。实际后果：

- 同一张图 + 同一段前置文本 → 图的 KV 可以复用（多轮对话里反复引用同一张图的典型场景）；
- 同一段文本 + 不同的图 → 从图开始的所有块都不命中，即使图后面的文本一样；
- 图之前的纯文本块不受影响。

`need_extra_keys()` 汇总了三个触发条件：有 `mm_features`、有 `lora_request`、有 `cache_salt`——本篇两个主角都在里面。

### 6. 显存账：encoder 输出与 KV 之争

**回到前面的例子**，把 2000 token 的 system prompt 换成一张图：

| | LLaVA 类（336×336，14 px patch，24×24=576 token） | Qwen2-VL 类（1024×1024，14 px patch，2×2 合并，1369 token） |
|---|---|---|
| 占位 token | 576 | 1369 |
| encoder 输出（hidden=8192，bf16） | `576 × 16 KB ≈ 9.4 MB` | `1369 × 16 KB ≈ 22 MB` |
| 这些 token 的 KV（320 KB/token，全部 8 卡） | `576 × 320 KB ≈ 184 MB` | `1369 × 320 KB ≈ 438 MB` |
| KV / encoder 输出 | **≈ 20×** | **≈ 20×** |
| 驻留时间 | 几步（prefill 期间） | 全请求（2350 步的 decode 都要读） |

Table: LLaVA 类与 Qwen2-VL 类一张图的显存账

**一张图真正贵的地方是它的 KV，不是 encoder 输出**——后者小 20 倍、活得短得多。这解释了为什么 encoder cache 只按 embedding 个数记一个上限、不像 KV 那样按块管理：上限是 `max(max_num_batched_tokens, 单个图片或视频的最大 token 数)`。以 Qwen2.5-VL 为例，单图最多 16,384 个 token；视频最多 14 帧、每 2 帧合成一组，7 × 16,384 = 114,688，比 `max_num_batched_tokens` 在 H100 上的默认值（`LLM` 类 16384、`vllm serve` 8192）都大，所以默认上限是 114,688 个 embedding，按本例 hidden 8192 算是 `114,688 × 16 KB ≈ 1.9 GB`，约占 80 GB 的 2%；用 `limit_mm_per_prompt` 关掉视频、只收图片时是 `16,384 × 16 KB ≈ 268 MB`。这个量级不值得精细管理；而图片占的 KV 直接进[《KV Cache》](/kv-cache-memory-core.html)那套按块管理的体系，[《Scheduler》](/scheduler-batch-and-fairness.html)的 Token Budget 也直接把 1369 个占位 token 当普通 prefill token 计费。

encoder **激活**的峰值是另一笔：ViT 对 1024×1024 图有 5476 个 patch（74 × 74，合并后才是 1369 个 token），注意力矩阵 `5476² × heads`，比它的输出大得多。vLLM 不试图精确算它，而是在 `profile_run()` 里用 `get_dummy_encoder_profile_inputs()`（`encoder_budget.py`）按 `mm_max_items_per_batch` 个最大尺寸的假图**实测一次峰值**，从可用显存里扣掉，剩下的才给 KV Cache。`skip_mm_profiling=True` 可以跳过以加快启动，代价是这部分显存需要用户自己预估——文档明说 "shifts the responsibility to users"。

CPU 侧还有 processor cache 的 `4 GiB × (api_server_count + dp_size)`。

### 7. 视频与音频：差在哪里

图像是多模态的基本形态；视频与音频各在一个维度上把它推到极端。

**视频**是"很多帧图片 + 时间维"：token 数 = 帧数 × 每帧 token，很容易几千甚至上万。`vllm/multimodal/video.py` 提供多种解码后端（`VideoLoader`：OpenCV、PyAV、TorchCodec、PyNvVideoCodec 硬解），`sample_frames_from_video()` 抽帧。token 太多时的对策是**剪枝**：`video_pruning_rate`（`MultiModalConfig`）启用 EVS（`vllm/multimodal/video_prune/evs.py`）等算法，按帧间相似度丢掉冗余 token——这正是 `PlaceholderRange.is_embed` 掩码存在的原因：占位区间长度不变，但只有掩码为真的位置真的填 encoder 输出。model runner 里有一段注释承认的 hack：开启剪枝时多段视频逐个编码而不合 batch，因为调度器按剪枝后的 token 数扣预算，而 encoder 的峰值显存按剪枝前算——预算与真实成本对不上。

**音频**的差异在模型结构：Whisper 一类是 encoder-decoder，音频 encoder 的输出不是 embedding 而是 cross-attention 的 K/V。vLLM 用 `EncoderDecoderCacheManager` 代替 `EncoderCacheManager`：所有 encoder 输入的 `start_pos=0`，只在第一步调度一次（`num_computed_tokens > 0` 后跳过），没有跨请求缓存；`SchedulerConfig.__post_init__` 对 encoder-decoder 模型**直接关闭 chunked prefill 与 prefix caching**（`disable_chunked_mm_input=True`、`enable_chunked_prefill=False`）——[《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html)的两个核心机制在这类模型上都不可用。`vllm/multimodal/audio.py` 负责重采样等预处理。

还有一种情况：Qwen-Omni 类的 `use_audio_in_video`，同一段占位符同时属于视频和音频两个 feature，`_gather_mm_embeddings()` 里 `is_mm_embed` 用 `|=` 合并两个掩码——`MultiModalBudget` 的注释也为此专门过滤了"没有独立占位符的模态"。

## 五、两个扩展叠加，以及它们留给硬件抽象与 PD 分离的问题

### 1. LoRA + 多模态

两者同时出现时有三个交叉点：

- `default_mm_loras`（`LoRAConfig`）：某个模态出现时自动挂指定 adapter，用于"只要有图就得用视觉微调"的模型——但一个请求只能有一个 adapter，多模态各带 adapter 时不生效；
- `enable_tower_connector_lora`：LoRA 不只挂在语言模型上，也挂在视觉塔和 connector 上。`_execute_mm_encoder()` 为 encoder batch 单独构造 `LoRAMapping`（`LoRAMappingType.TOWER` / `CONNECTOR`），因为 encoder batch 的结构（按图）与 decoder batch（按 token）不同；
- 此时 encoder 输出依赖 adapter，所以 `identifier = f"{lora_name}:{mm_hash}"`——同一张图在两个 adapter 下是两份 encoder cache，也是两份 KV。

### 2. 留给《硬件解耦》的问题

- LoRA 的 kernel 是 Triton 写的，`get_punica_wrapper()`（`vllm/lora/punica_wrapper/punica_selector.py`）按平台选 `PunicaWrapperGPU` / `PunicaWrapperCPU` / `PunicaWrapperXPU`，算子目录也分 `ops/triton_ops`、`ops/torch_ops`、`ops/xpu_ops`。一个新硬件要支持 multi-LoRA，是重写这两个 kernel，还是退回 `torch_ops` 的逐 adapter 循环？后者在 decode 下的 launch 成本，[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)已经算过。
- ViT 的注意力与 decoder 的 paged attention 是两套后端：`get_vit_attn_backend()`（`vllm/model_executor/models/vision.py`）与 `mm_encoder_attn_backend` 单独选择，`mm_encoder_attn_dtype="fp8"` 单独量化。硬件抽象层要同时覆盖两种注意力形态。
- 视频解码可以走 GPU 硬解（PyNvVideoCodec），这是 NVIDIA 特有的能力——平台抽象要不要把"预处理"也纳入？

### 3. 放回《PD 分离》的问题

[《PD 分离》](/prefill-decode-disaggregation.html)讲 PD 分离时，隐含的仍是「一个模型、一串 token」。把本篇的两个扩展放回去，有三个它没有回答的问题：

- **encoder 放哪一侧？** 它的输出只在 prefill 时需要，自然属于 P 侧；但 P 侧的显存本来就要给大 batch 的 prefill 激活，ViT 的峰值激活会挤它。v0.27.1 已经有第三种选择的骨架：`ECTransferConfig`（`vllm/config/ec_transfer.py`）与 `vllm/distributed/ec_transfer/` 定义了 encoder cache 的 producer / consumer，`mm_encoder_only=True` 让一个实例只跑 encoder，调度器里 `_try_schedule_encoder_inputs()` 的 `external_load_encoder_input` 分支对应"encoder 输出从远端来"。E/P/D 三池分离的问题是：encoder 输出（每张图 9–22 MB）值不值得走一次网络？
- **LoRA 在两个池怎么同步？** KV 的块哈希包含 `lora_name`，P 侧算出的 KV 只对同一个 adapter 有效；D 侧必须有同一个 adapter 且槽位可用，否则传过来的 KV 无法使用。两个池的 `max_loras`、adapter 集合、LRU 状态如何保持一致，是 PD 分离下 multi-LoRA 的新问题。
- **处理器缓存在哪一侧？** `mm_processor_cache` 在 API 进程与引擎进程之间；PD 分离后请求要经过 P 和 D 两个引擎，图片张量是传两次、还是 D 侧根本不需要（只需要 KV）？

### 4. 两个扩展的开销对照

把第三章第 4 节和第四章第 6 节的账放到一张表里，回答开头问的"代价是多少"（数字仍是前面的例子：Llama-3-70B、8×H100、TP=8）：

| | multi-LoRA | 多模态 |
|---|---|---|
| **显存：静态** | `max_loras × max_lora_rank` 买断：8 个 rank-16 槽位 ≈ **1.44 GB / 卡**，= 36K token 的 KV 或 15 个例子请求；CUDA graph 多录一套 | encoder 激活峰值：`profile_run()` 实测后从可用显存里扣掉（ViT 对 1024² 图有 5476 个 patch 的注意力）；encoder cache 上限 `max(max_num_batched_tokens, 单项最大 token 数)` 个 embedding：Qwen2.5-VL 默认 114,688 个 ≈ 1.9 GB，只收图片时 16,384 个 ≈ 268 MB |
| **显存：动态** | fp32 中间缓冲 `[num_slices, tokens, r]`，每层 KB 级；CPU 侧 `max_cpu_loras × 414 MB` × worker 数 | 一张图的 encoder 输出 9–22 MB、只活几步<br/>**它占的 KV 184–438 MB、活全程**（≈ 20×）<br/>CPU 侧 processor cache `4 GiB × (api_server_count + dp_size)` |
| **计算与 launch** | FLOPs +0.2%<br/>**+1120 次 kernel launch / 步**（7 模块 × 2 × 80 层），必须进 CUDA graph<br/>每步一次 `sort` + `unique` | encoder 是 decoder 之前的一次独立 forward，可有自己的 CUDA graph；占位 token 的 decoder 计算与普通 token 相同 |
| **调度新约束** | 一步内活跃 adapter 数 ≤ `max_loras`，超出的 waiting 请求被跳过（FCFS 被打破，无 aging）；新 adapter 首次加载时整个 batch 同步等磁盘 | encoder compute budget（每步 ≤ `max(max_num_batched_tokens, 单项最大 token 数)` 个 embedding），一张图整体编码不可拆<br/>预算不够则 `num_new_tokens` 截到图之前，甚至为 0<br/>encoder-decoder 模型关闭 chunked prefill 与 prefix cache |
| **正确性 / 隔离** | 块哈希 `extra_keys` 加 `lora_name`：同一前缀在不同 adapter 下是两条哈希链、两份块 | 块哈希 `extra_keys` 加 `(mm_hash, 图起点相对块起点的偏移)`：相同 token 序列、不同图 → 从图开始全部不命中 |

Table: multi-LoRA 与多模态的开销对照

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

**chat template 与输入渲染（第二章）**

| 想看什么 | 从哪开始 |
|---|---|
| 入口 | `vllm/entrypoints/openai/chat_completion/serving.py` → `OpenAIServingChat._create_chat_completion()` / `render_chat_request()` |
| 请求字段与 `ChatParams` | `vllm/entrypoints/openai/chat_completion/protocol.py` → `ChatCompletionRequest`（`add_generation_prompt`、`continue_final_message`、`chat_template_kwargs`、`add_special_tokens`）、`build_chat_params()`；`vllm/renderers/params.py` → `ChatParams` |
| **校验与渲染编排** | `vllm/renderers/online_renderer.py` → `OnlineRenderer.render_chat()`（tool_choice 校验）、`validate_chat_template()`、`preprocess_chat()`（含 `adjust_request()`） |
| 消息解析、图片占位 | `vllm/entrypoints/chat_utils.py` → `parse_chat_messages()`、`_parse_chat_message_content()`、`MultiModalItemTracker.add()`、`_get_full_multimodal_text_prompt()`、`_postprocess_messages()` |
| **选模板、套模板** | `vllm/renderers/hf.py` → `resolve_chat_template()`、`safe_apply_chat_template()`、`resolve_chat_template_kwargs()`、`HfRenderer.render_messages()` |
| content format 检测 | `vllm/renderers/hf.py` → `resolve_chat_template_content_format()`、`_detect_content_format()` |
| 分词与多模态展开 | `vllm/renderers/base.py` → `BaseRenderer.render_chat_async()`、`tokenize_prompts_async()`、`process_for_engine_async()`、`_process_multimodal()`；按 tokenizer 模式选渲染器：`vllm/renderers/registry.py` |
| 组装 `EngineCoreRequest` | `vllm/v1/engine/async_llm.py` → `AsyncLLM.add_request()`；`vllm/v1/engine/input_processor.py` → `InputProcessor.process_inputs()`；发往 EngineCore：`vllm/v1/engine/core_client.py` → `AsyncMPClient.add_request_async()`；停止 token：`vllm/sampling_params.py` → `SamplingParams.update_from_generation_config()` |
| 启动参数 | `vllm/entrypoints/openai/cli_args.py` → `--chat-template`、`--chat-template-content-format`、`--trust-request-chat-template`、`--default-chat-template-kwargs`、`--enable-auto-tool-choice`、`--tool-call-parser`、`--exclude-tools-when-tool-choice-none` |
| 带工具调用的模板样例 | `examples/tool_chat_template_*.jinja` |
| 排查 | `vllm/entrypoints/serve/tokenize/`（`POST /tokenize`，`TokenizeChatRequest.return_token_strs`） |

Table: chat template 与输入渲染源码导航

**multi-LoRA**

| 想看什么 | 从哪开始 |
|---|---|
| 配置 | `vllm/config/lora.py` → `LoRAConfig`（`max_loras`、`max_lora_rank`、`max_cpu_loras`、`fully_sharded_loras`、`lora_dtype`、`specialize_active_lora`、`enable_tower_connector_lora`） |
| 请求对象 | `vllm/lora/request.py` → `LoRARequest` |
| **Triton kernel** | `vllm/lora/ops/triton_ops/lora_shrink_op.py`（`_lora_shrink_kernel`）、`lora_expand_op.py`、`lora_kernel_metadata.py`（`LoRAKernelMeta.prepare_tensors()`）；MoE 版 `fused_moe_lora_op.py` |
| Punica wrapper | `vllm/lora/punica_wrapper/punica_gpu.py` → `PunicaWrapperGPU.add_lora_linear()` / `add_shrink()` / `add_expand()` / `update_metadata()`<br/>基类 `punica_base.py`<br/>平台选择 `punica_selector.py` |
| LoRA 层 | `vllm/lora/layers/base_linear.py` → `BaseLinearLayerWithLoRA.create_lora_weights()` / `set_lora()` / `apply()`<br/>`column_parallel_linear.py`、`row_parallel_linear.py`（含 `*WithShardedLoRA`）、`vocal_parallel_embedding.py`、`logits_processor.py`（`LogitsProcessorWithLoRA`）、`fused_moe.py`<br/>`layers/utils.py` → `LoRAMapping`、`LoRAMappingType` |
| **槽位与 LRU** | `vllm/lora/model_manager.py` → `LoRAModelManager.activate_adapter()`、`LRUCacheLoRAModelManager`、`AdapterLRUCache` |
| worker 侧加载 | `vllm/lora/worker_manager.py` → `LRUCacheWorkerLoRAManager.add_adapter()` / `_apply_adapters()`<br/>`vllm/lora/peft_helper.py` → `PEFTHelper`<br/>`vllm/lora/lora_model.py` → `LoRAModel.from_local_checkpoint()` |
| runner 侧映射 | `vllm/v1/worker/lora_model_runner_mixin.py` → `LoRAModelRunnerMixin.set_active_loras()`；`vllm/v1/worker/gpu_input_batch.py` → `InputBatch.make_lora_inputs()`、`request_lora_mapping` |
| 调度器约束 | `vllm/v1/core/sched/scheduler.py` → `Scheduler.schedule()` 中的 `scheduled_loras` |
| prefix cache 隔离 | `vllm/v1/core/kv_cache_utils.py` → `_gen_lora_extra_hash_keys()`、`generate_block_hash_extra_keys()`、`need_extra_keys()` |
| CUDA graph | `vllm/forward_context.py` → `BatchDescriptor.has_lora / num_active_loras`<br/>`vllm/v1/cudagraph_dispatcher.py` → `CudagraphDispatcher._get_lora_cases()`<br/>`vllm/lora/utils.py` → `get_captured_lora_counts()`<br/>`vllm/config/compilation.py` → `cudagraph_specialize_lora` |
| 动态加载 | `vllm/entrypoints/openai/models/serving.py` → `load_lora_adapter()` / `unload_lora_adapter()`<br/>`vllm/lora/resolver.py` → `LoRAResolver`<br/>`vllm/envs.py` → `VLLM_ALLOW_RUNTIME_LORA_UPDATING`、`VLLM_LORA_RESOLVER_CACHE_DIR` |

Table: multi-LoRA 源码导航

**多模态**

| 想看什么 | 从哪开始 |
|---|---|
| 配置 | `vllm/config/multimodal.py` → `MultiModalConfig`（`mm_processor_cache_gb`、`mm_processor_cache_type`、`mm_hasher_algorithm`、`mm_encoder_tp_mode`、`mm_encoder_attn_backend`、`skip_mm_profiling`、`video_pruning_rate`）；`vllm/config/scheduler.py` → `max_num_encoder_input_tokens`、`encoder_cache_size`、`disable_chunked_mm_input` |
| **输入处理** | `vllm/multimodal/processing/processor.py` → `BaseMultiModalProcessor.apply()` / `_cached_apply_hf_processor()` / `_call_hf_processor()`、`PromptReplacement`、`PromptInsertion`；`vllm/multimodal/registry.py` → `MultiModalRegistry` |
| 数据结构 | `vllm/multimodal/inputs.py` → `PlaceholderRange`、`MultiModalFeatureSpec`、`MultiModalKwargsItem` |
| 哈希 | `vllm/multimodal/hasher.py` → `MultiModalHasher.hash_kwargs()`；`vllm/v1/engine/input_processor.py` → `InputProcessor._get_mm_identifier()` |
| processor cache | `vllm/multimodal/cache.py` → `MultiModalProcessorSenderCache` / `MultiModalReceiverCache` / `ShmObjectStoreSenderCache` |
| **encoder 预算** | `vllm/multimodal/encoder_budget.py` → `MultiModalBudget`、`get_dummy_encoder_profile_inputs()`；`vllm/v1/core/encoder_cache_manager.py` → `compute_mm_encoder_budget()` |
| **encoder cache 的账** | `vllm/v1/core/encoder_cache_manager.py` → `EncoderCacheManager`（`check_and_update_cache()` / `can_allocate()` / `allocate()` / `free_encoder_input()`）、`EncoderDecoderCacheManager` |
| 调度器侧 | `vllm/v1/core/sched/scheduler.py` → `_try_schedule_encoder_inputs()`、`_free_encoder_inputs()`；`vllm/v1/core/sched/output.py` → `SchedulerOutput.scheduled_encoder_inputs` / `free_encoder_mm_hashes` |
| **runner 侧** | `vllm/v1/worker/gpu_model_runner.py` → `_execute_mm_encoder()`、`_gather_mm_embeddings()`、`encoder_cache`<br/>`vllm/v1/worker/utils.py` → `group_and_batch_mm_kwargs()`<br/>`vllm/v1/worker/encoder_cudagraph.py` → `EncoderCudaGraphManager` |
| embedding 合并 | `vllm/model_executor/models/utils.py` → `_merge_multimodal_embeddings()`；`vllm/model_executor/models/interfaces.py` → `SupportsMultiModal.embed_multimodal()` / `embed_input_ids()` |
| ViT 侧 TP / 注意力 | `vllm/model_executor/models/vision.py` → `run_dp_sharded_vision_model()`、`get_vit_attn_backend()` |
| prefix cache 隔离 | `vllm/v1/core/kv_cache_utils.py` → `_gen_mm_extra_hash_keys()` |
| 视频 / 音频 | `vllm/multimodal/video.py`（`VideoLoader` 及各后端）、`vllm/multimodal/video_prune/evs.py`、`vllm/multimodal/audio.py` |
| encoder 分离 | `vllm/config/ec_transfer.py` → `ECTransferConfig`；`vllm/distributed/ec_transfer/` |

Table: 多模态源码导航

</details>

## 六、本文小结

- 在 LoRA 和图片之前，每个 chat 请求的对话、工具定义、`tool_choice` 和模板开关都要在 API Server 进程里被渲染成一串 token id：`OnlineRenderer.render_chat()` 校验，`parse_chat_messages()` 整理消息、收走图片留下占位，`safe_apply_chat_template()` 用四级优先级选出的 Jinja 模板渲染文本，分词后多模态处理器把一个占位展开成 N 个，`InputProcessor` 组装 `EngineCoreRequest` 并把 `generation_config` 的结束 token 并进停止集合。引擎侧只看到 `prompt_token_ids`。
- 模板就是模型的训练格式。Qwen2.5-7B-Instruct 的例子里工具定义占 132 / 232 个 token、渲染在 system 段最前面，所以工具列表逐字相同的请求才共享前缀；`<tool_call>` 是普通 token 而轮次标记是特殊 token。模板配错的故障都不报错：工具段没渲染（工具从不被调用）、轮次标记不是这个模型的（答非所问或停不下来）、漏了助手轮开头、思考开关被静默过滤、工具格式与 `--tool-call-parser` 不配——用 `POST /tokenize` 看渲染结果排查。
- 单模型 serving 隐含三个假设：batch 内所有 token 乘同一份权重、输入 embedding 是查表、相同 token 前缀有相同 KV。multi-LoRA 打破第一条，多模态打破第二条，两者都打破第三条——所以 `hash_block_tokens()` 的 `extra_keys` 里同时有 `lora_name` 和 `(mm_hash, 块内偏移)`。
- multi-LoRA 的核心是一个 kernel 处理全部 adapter：Triton 的 `lora_shrink` / `lora_expand` 用 grid 的第三维遍历 adapter，用排序后的 token 索引 gather 各自的行，`lora_id == -1` 的 program 早退。每个 LoRA 层每步多两次 launch 和一块 fp32 缓冲；FLOPs 只多 0.2%。
- adapter 权重按槽位静态堆在 GPU 上（`lora_a_stacked [max_loras, 1, r, in]`），大小由 `max_loras × max_lora_rank` 买断而与实际加载无关：例子里 8 个 rank-16 槽位 ≈ 1.44 GB/卡，等于 15 个请求的 KV。`LoRAModelManager` 用两层 LRU（CPU `max_cpu_loras`、GPU `max_loras`）换入换出，激活 = 逐层 H2D 拷贝；第一个用到新 adapter 的请求会让整个 batch 同步等磁盘。
- `max_loras` 成了调度器的新准入约束（超出的 waiting 请求被跳过，冷门 adapter 可能饿死）；CUDA graph 按有无 LoRA 各录一套（默认），`specialize_active_lora` 再按活跃数分桶；量化基座不影响 LoRA 路径，LoRA 权重始终是 bf16。
- 多模态复用 HF processor 做预处理，用 `PlaceholderRange` 记录占位符，`MultiModalHasher` 对原始输入哈希以驱动两级缓存（processor cache 与 encoder cache）；embedding 阶段用 `is_mm_embed` 布尔掩码把 encoder 输出就地散射进去，chunk 边界可以切在一张图中间。
- encoder 是 decoder forward 之前的一次独立计算，有自己的预算（`encoder_compute_budget`、`encoder_cache_size`，都等于 `max(max_num_batched_tokens, 单个图片或视频的最大 token 数)`，单位是 embedding 数，Qwen2.5-VL 默认 114,688）；一张图必须整体编码，预算不够就把 `num_new_tokens` 截到图之前——这是 Token Budget 模型的第一个例外。`EncoderCacheManager` 只记账，输出在图 prefill 完后即可释放，驻留只有几步。
- 显存上，一张图真正贵的是它的 KV（≈ 20× encoder 输出、活全程），encoder 输出本身小且短命；encoder 激活峰值靠 `profile_run()` 实测扣除。视频用 `is_embed` 掩码支持剪枝，音频的 encoder-decoder 结构让 chunked prefill 与 prefix cache 双双失效。
- 两者都把问题留给了硬件抽象（[《硬件解耦》](/hardware-abstraction-and-portability.html)）与 PD 分离（[《PD 分离》](/prefill-decode-disaggregation.html)）：Triton kernel 与 ViT 注意力后端如何跨硬件；encoder 放 P 侧还是独立成池（`ECTransferConfig` 已是骨架）、两个池的 adapter 集合如何一致。

## 七、自测

1. `max_loras = 8`、`max_lora_rank = 16`、Llama-3-70B TP8 全部线性层挂 LoRA：每卡的 LoRA 槽位占多少显存？与实际加载几个 adapter 有关吗？

   <details markdown="1"><summary>答案</summary>

   约 1.44 GB / 卡（文中数字），等于 15 个请求的 KV；无关——槽位按 `max_loras × max_lora_rank` 静态分配，加载 1 个还是 8 个都占这么多。

   </details>

2. 一个 batch 里 3 个请求用 adapter A、5 个用 B、2 个不用，`lora_shrink` kernel 怎么处理？

   <details markdown="1"><summary>答案</summary>

   token 按 adapter id 排序、记下每段的起止；grid 第三维遍历 adapter（A、B），每个 program 用索引 gather 自己那几行做 $$x A^T$$；`lora_id == -1` 的 2 个请求所在 program 直接返回。一次 launch 处理全部 adapter，不按 adapter 循环。

   </details>

3. 第一个用到新 adapter 的请求会让整个 batch 慢一下，为什么？`max_loras` 为什么成了调度约束？

   <details markdown="1"><summary>答案</summary>

   adapter 要从 CPU LRU 换入 GPU 槽位——逐层 H2D 拷贝几十到几百 MB，在这一步的关键路径上；GPU 槽位只有 `max_loras` 个，需要第 9 个 adapter 的 waiting 请求会被跳过（冷门 adapter 可能饿死），直到有槽位释放。

   </details>

4. 一张图的 encoder 输出、它的 image token 在 decoder 里的 KV，哪个大、哪个活得久？chunked prefill 能把图切在中间吗？

   <details markdown="1"><summary>答案</summary>

   KV 约是 encoder 输出的 20 倍（每层每 KV head 都存一份）且活到请求结束；encoder 输出在图 prefill 完后即可释放。能——embedding 阶段用 `is_mm_embed` 掩码按位置散射，但 encoder 必须整图一次算完（`encoder_compute_budget` 不够就把 `num_new_tokens` 截到图之前）。

   </details>

5. Prefix Cache 的 `extra_keys` 为什么要带 `lora_name` 与 `(mm_hash, 块内偏移)`？漏掉会怎样？

   <details markdown="1"><summary>答案</summary>

   同样的 token 前缀在不同 LoRA 下经过不同的权重、KV 不同；同一个 `<image>` 占位 token 在不同图片下 KV 不同——漏掉就会把别的请求的 KV 块当成自己的复用，输出错误且难以察觉。

   </details>

6. 同一个 Qwen2.5-7B-Instruct 服务，一批请求 `tools` 完全相同，另一批每个请求把工具顺序随机打乱。两批的 prefix cache 命中有什么区别？如果服务端用 `--chat-template` 换成一份不含 `tools` 分支的 ChatML 模板，带工具的请求会得到什么响应？

   <details markdown="1"><summary>答案</summary>

   第一批共享 system 段里那 132 个 token 的工具定义，前缀能命中；第二批工具段的 token 各不相同，块哈希从工具段开始就对不上，后面整段对话都要重算。换成不含 `tools` 分支的模板后，工具定义根本不进 prompt：请求照常返回 200，模型按普通问答作答，`tool_calls` 为空——用 `POST /tokenize` 看渲染结果就能发现工具段不见了。

   </details>

[^q0]: 单模型 serving 隐含三个假设：batch 内所有 token 乘同一份权重、输入 embedding 是查表、相同 token 前缀有相同 KV。multi-LoRA 打破第一条（每个请求要乘自己的 $$\Delta W = BA$$）；多模态打破第二条（image token 的 embedding 是 encoder 算出来的，一张图必须整体编码，Token Budget 的第一个例外）；两者都打破第三条（同样的前缀在不同 LoRA 或不同图片下 KV 不同）。详见[第一章](#一总览假设在哪里破了)、[第五章](#五两个扩展叠加以及它们留给硬件抽象与-pd-分离的问题)。
[^q1]: **LoRA**：一个 kernel 处理全部 adapter——Triton 的 `lora_shrink` / `lora_expand` 用 grid 的第三维遍历 adapter、按排序后的 token 索引 gather；adapter 权重按槽位静态堆在 GPU 上，大小由 `max_loras × max_lora_rank` 买断（8 个 rank-16 槽位约 1.44 GB / 卡，等于 15 个请求的 KV）；`LoRAModelManager` 两层 LRU 换入换出；`max_loras` 成了调度器的新准入约束，CUDA Graph 按有无 LoRA 各录一套。代价：每个 LoRA 层每步多两次 launch 与一块 fp32 缓冲，FLOPs 只多 0.2%（[第三章](#三multi-lora同一个-batch每一行乘不同的权重)）。**多模态**：复用 HF processor 预处理、`PlaceholderRange` 记占位符、`MultiModalHasher` 对原始输入哈希驱动两级缓存；embedding 阶段用 `is_mm_embed` 掩码把 encoder 输出就地散射进序列；encoder 有自己的预算（`encoder_compute_budget` / `encoder_cache_size`）。显存上一张图真正贵的是它的 KV（约 20 倍于 encoder 输出、活全程）（[第四章](#四多模态一部分-embedding-不是查表得来的)）。**前缀**：`hash_block_tokens()` 的 `extra_keys` 里同时有 `lora_name` 与 `(mm_hash, 块内偏移)`（[第五章](#五两个扩展叠加以及它们留给硬件抽象与-pd-分离的问题)）。
[^q2]: 全在 API Server 进程里，分七步：`OnlineRenderer.render_chat()` 校验 `tool_choice` 与启动参数、把 `tools` 转成 dict；`parse_chat_messages()` 把消息整理成模板认识的形式，图片收进 `mm_data` 并留下占位，历史 `tool_calls` 的 `arguments` 从字符串解析成 dict；`safe_apply_chat_template()` 按 `--chat-template` → processor 模板（仅无 `tools` 时）→ `tokenizer_config.json` → 兜底文件的顺序选模板，渲染出文本；分词（`add_special_tokens` 默认关）；多模态处理器把一个占位展开成 N 个；`Parser.adjust_request()` 按 `tool_choice` 改写请求；最后 `InputProcessor.process_inputs()` 组装 `EngineCoreRequest`，并把 `generation_config` 的结束 token 并进停止集合。详见[第二章第 2 节](#2-渲染流水线从-http-请求到-enginecorerequest)、[第 3 节](#3-chat-template-从哪来content-format-与图片占位)。
[^q3]: 几乎都不报错，只是输出不对：模板不渲染工具时模型不知道有工具，响应 200 但 `tool_calls` 为空；轮次标记不是这个模型的（如 Qwen2.5 上套 Llama 3 模板，`<|eot_id|>` 被切成 7 个普通 token），模型答非所问或停不下来；结束一轮的 token 不在停止集合里也停不下来；`add_generation_prompt=false` 时模型可能替用户接着说；模板不认的 `chat_template_kwargs` 被静默过滤；工具格式和 `--tool-call-parser` 不配时，调用要么让每个请求失败、要么作为普通 `content` 返回。详见[第二章第 4 节](#4-实例两轮对话加一个工具渲染出来是什么)、[第 5 节](#5-模板与模型不配时会怎样)。
