---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（09）：Agentic rollout——多了环境，GPU 侧怎样变"
subtitle: "Agentic Rollout: What Changes on the GPU Side"
tags: [RL, verl, Agent, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-30
date: 2026-07-22
---

> **更新 @2026-12-30**：本文以 verl v0.10.0、vLLM v0.35.0 为准。verl 的多轮 token 拼接只剩 Continuous Token 一条路径，启动时会对照 chat template 检查一遍。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

前面各篇的 rollout 只有一件事：推理引擎批量生成。Agent 训练里，模型写一段，调一次工具，等环境执行完，把结果接到上下文后面，再接着写，一条轨迹这样来回二十轮。

本篇用一个例子讲到底：8B 模型，32 张 H100 做 rollout，500 个代码任务，每个任务 $$G = 8$$ 条轨迹，每轮模型写 400 个 token（约 10 秒），环境执行 30 秒，返回 1600 个 token。

容易想到的是：四分之三的时间在等环境，GPU 应该很闲。实际相反。等环境的时候卡去算别的轨迹，同时在跑的轨迹有 1800 条，KV 池只放得下三分之一，等环境的那 30 秒里 KV 被逐出，下一轮要把整个上下文重新 prefill。这一步的 GPU 工作量，32 张卡在 30 分钟里做不完。

本篇的核心问题：

> **rollout 多了环境之后，GPU 侧的工作量怎样变，卡为什么反而不够？[^q0] 在推理引擎这一侧能做什么？[^q1]**

本篇只把环境看成「平均等 30 秒」。沙箱怎样建、怎样隔离、几千个怎样一起跑，在[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html)。算法侧（mask、奖励、轨迹级优势）在[《后训练》的《Agent RL》](/agentic-rl-tool-use-environments-and-trajectories.html)，这里只用两条结论：一条轨迹是一条样本，环境写的 token 不进 loss。

## 一、总览

先看一条轨迹怎样一轮轮长出来，再看它给推理引擎带来什么问题，然后算出这一步要多少卡，最后落到 verl 的代码。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一条轨迹怎样生成，KV 能不能留住，要多少卡，落到 verl
flowchart TB
    C2["<b>一条轨迹怎样生成（第二章）</b><br/>• 生成 → 调工具 → 追加，重复 20 轮<br/>• token 连续性与 response_mask<br/>• 等环境的 30 秒里，哪些东西还在"]
    C3["<b>推理引擎侧（第三章）</b><br/>• 前缀缓存命中与 KV 逐出<br/>• 粘性路由、低并发 decode<br/>• rollout 的 PD 分离"]
    C4["<b>GPU 账（第四章）</b><br/>• 1800 条同时在跑，每卡 56 条<br/>• 光 decode 约 1880 秒，GPU 是瓶颈<br/>• 换一种任务，哪些数会变"]
    C5["<b>verl 的 agent loop（第五章）</b><br/>• 组件落点<br/>• 一条轨迹在 v1 里的路<br/>• 多模态"]
    C2 -->|"每轮都要接着生成，KV 还在吗"| C3
    C3 -->|"命中率和并发定了，算秒数"| C4
    C4 -->|"落到代码"| C5
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff8e1,stroke:#f9a825;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    classDef d fill:#f5f5f5,stroke:#616161;
    class C2 a;
    class C3 b;
    class C4 c;
    class C5 d;
```

**说明**：

- **一条轨迹怎样生成**：模型和环境交替往同一串 token 后面接；接错一个 id，训练用的序列就和采样时不同（[第二章](#二一条轨迹怎样生成)）。
- **推理引擎侧**：KV 留得住，每轮只算新增的；留不住，每轮从头算，差约十倍（[第三章](#三推理引擎侧)）。
- **GPU 账**：把 decode、prefill、训练各要多少秒算出来，得到 rollout 要 36–62 张卡（[第四章](#四gpu-账32-张卡要算多久)）。
- **verl 的 agent loop**：上面这些事由哪几个组件做（[第五章](#五verl-的-agent-loop)）。

### 1. 从批量生成到模型与环境交替

| | 单轮 RL 的 rollout | Agent RL 的 rollout |
|---|---|---|
| 流程 | 推理引擎 generate(prompts) → 回答 | 生成 → 解析工具调用 → 环境执行 → 追加 → 再生成 … |
| 一条样本 | 一次生成 | 一条几十轮的轨迹，几万 token，八成来自环境 |
| 时间由什么决定 | 回答长度 | 环境耗时 × 轮数，方差大一个量级 |
| KV | 用完就扔 | 要跨轮复用，否则 prefill 按轮数的平方涨 |
| reward | 规则 / RM | 测试结果、环境状态、生成式评判，本身是服务 |
| 参与者 | 推理引擎 | 推理引擎、agent loop worker、工具网关、沙箱集群、reward 服务、样本缓冲 |

Table: 单轮 RL 与 Agent RL 的 rollout 对照

### 2. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | 一条轨迹怎样生成 | 一条轨迹由什么组成，token 怎样接，等环境时哪些东西还在 |
| 三 | 推理引擎侧 | KV 留得住吗，留不住时有哪些办法 |
| 四 | GPU 账 | 这一步要多少秒、多少卡，换一种任务怎样变 |
| 五 | verl 的 agent loop | 由哪些组件做，一条轨迹经过哪些函数 |
| 六 | 小结 | 要点、速查表 |
| 七 | 自测 | — |

Table: 本文的章节安排

## 二、一条轨迹怎样生成

### 1. 二十轮：生成、调工具、追加

![一条 20 轮的轨迹：谁写的、mask 是几、上下文涨到多长](/img/in-post/agentic-rollout-trajectory-strip.svg)

**说明**：

- 每轮，模型写约 400 个 token，最后是一次工具调用，例如 `run_tests("tests/")`；环境执行完，返回约 1600 个 token 的输出，接在后面。
- 第 20 轮模型写「任务完成」，不再调工具，轨迹结束。上下文从 2K 涨到约 40K。
- `response_mask` 标出每个位置是谁写的：1 是模型，0 是环境。loss 只算 1 的位置，因为环境的输出不是模型选出来的。
- 前向和反向要经过全部位置，所以每个有效训练 token 的代价是单轮的约 5 倍（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）。

整条轨迹是**一条样本**：`prompt_ids` 是题目，`response_ids` 是后面全部 token。reward 在轨迹结束后算一次，例如最后一次测试是否全部通过。GRPO 的一组是同一个任务的 $$G$$ 条轨迹，优势在组内归一化，与单轮相同。

下面用缩小的例子逐步走一遍：题目 4 个 token，两轮分别生成 3 个和 2 个，工具输出 1 个，另补 3 个轮边界 token。

{% include anim.html name="agentic-rollout-what-changes-on-the-gpu-side-tool-agent-loop-steps" title="ToolAgentLoop 的状态机与 prompt_ids、response_mask、response_logprobs 一起增长的逐步演示（缩小为 prompt 4 个 token、两轮生成 3 + 2 个、工具输出 1 + 3 个）" %}

### 2. token 连续性：只编码新增的，不重编旧的

环境返回的是**文本**，模型消费的是 **token id**。最省事的写法是：把模型写的 id 解码成文本，拼上工具输出，整体再编码一遍。这样会出错，因为解码再编码不一定得到原来的 id。

![把已生成的 token 解码后再编码，会得到另一串 id](/img/in-post/agentic-rollout-retokenize-boundary.svg)

图里的 id 是用 Qwen3 的分词器实际跑出来的。

**说明**：

- 模型分两次写出 `"}` 和换行，是 9207 和 198 两个 token。
- 分词器有一个现成的 token 正好是「`"}` 加换行」，编号 16707。整体再编码时它选这一个，4 个 token 变成 3 个。
- 采样时记下的 $$\log \pi_{rollout}$$ 是按 4 个位置记的，从这里起全部对不上。训练看到的序列，也不是模型当时写的序列。
- 正确做法：旧的 id 一个不动，只编码新增的 tool 消息，直接接在后面。

除了重编，还有两处要小心：

- **轮边界**：模型写到 `<|im_end|>` 就停了，而 chat template 在它后面还有一个换行（图里绿色的 198）。只拼接时要自己补上。Qwen、GLM、MiniMax 的模板在这里各不相同，补错一个换行，整个训练分布就带上一个系统偏移。
- **思考内容**：推理模型的 `<think>` 段在下一轮里留还是删，由模板决定（Qwen3 的模板默认只保留最后一轮的思考）。训练时看到的序列要与采样时一致。

单轮 RL 一次生成完，没有拼接，也就没有这个问题。[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html#五偏离二训推不一致)讲的训推不一致是同一串 token 算出的数值不同，这里是**序列本身不同**，后者用任何权重都修不了。

> [!NOTE] verl 怎样保证拼接正确
>
> verl 把这层做成 **Continuous Token**，内置的 agent loop 只走这条路径。`create_continuous_token_builder` 按 `config.json` 的 `model_type` 选 builder：Qwen 的 `QwenContinuousTokenBuilder` 看到序列停在 `<|im_end|>`，就补一个换行。
>
> 认不出的 `model_type` 退回通用 builder，不补任何边界 token。退错了训练不会报错，所以每个 worker 在第一次 rollout 之前，先用几段固定对话对照 chat template 检查一遍，轮边界对不上就抛错（`rollout.multi_turn.tokenization_sanity_check_mode`，默认 `strict`）。

### 3. 每条轨迹一个协程

一条轨迹大部分时间在等：等生成，等工具。几千条轨迹如果各占一个线程，线程数就先撑不住了。verl 给每条轨迹一个**协程**，等的时候让出 CPU：

- `AgentLoopManager` 把一批 prompt 切成块，发给若干 `AgentLoopWorker`（Ray actor，CPU 进程）；
- 每个 worker 给每条轨迹起一个 `AgentLoopBase.run()` 协程，里面 `await llm_client.generate(...)`，再 `await tool.execute(...)`；
- 用户只实现 `run()`，即「给一个 prompt，怎样跑到底」。工具、反思、多 agent 都是它内部的事，框架负责推理服务的负载均衡和样本收集。

agent loop worker 只做协调，不做推理，也不跑测试。它的瓶颈是协程数和 Python 的异步调度，所以 `num_workers` 要按同时在跑的轨迹数来配。

### 4. 等环境的 30 秒里，哪些东西还在

![一条轨迹的两轮里，协程、GPU、KV、沙箱各在做什么](/img/in-post/agentic-rollout-two-rounds-lanes.svg)

**说明**：

- 生成的 10 秒里，GPU 和 KV 在用，沙箱的 CPU 闲着；等环境的 30 秒正好反过来。
- GPU 没有空等：这条轨迹在等环境，它就去算别的轨迹。
- 红色那段是问题所在：KV 还占着显存，但没有请求在用它，别的轨迹一来就可能把它挤掉。

把一条轨迹占着的东西全列出来，看等环境时各自还在不在：

| 对象 | 在哪里 | 活多久 | 等环境的 30 秒里还在不在 | 谁在等它 |
|---|---|---|---|---|
| 上下文 token（最终 40K） | agent loop worker 的内存 | 整条轨迹 | 在，只有几十到几百 KB | — |
| 轨迹的 KV | 推理引擎的 KV 池 | 理想是整条轨迹，实际看逐出 | **常常不在** | 下一轮的 prefill |
| 沙箱与它的文件 | CPU 集群（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#二一个沙箱的一生)） | 整条轨迹，或一次执行 | 在，正是它在干活 | 轨迹的下一轮 |
| 工具网关里的会话 | 网关进程 | 整条轨迹 | 在 | 靠它找回同一个沙箱、同一个推理实例 |
| `AgentLoopBase.run()` 的协程 | agent loop worker | 整条轨迹 | 在，挂在 `await` 上 | — |
| 一次工具调用的中间结果 | 沙箱 → 网关 → worker | 一轮 | 本轮结束就丢 | — |
| 判分任务 | reward 服务 | 轨迹结束后一次 | 还没开始 | 训练器 |
| `response_mask` | agent loop worker | 到训练结束 | 在 | 训练的 loss |
| 各层的超时、重试、丢弃计数 | 网关、沙箱调度器、replay buffer 各一套 | 整个作业 | 在 | 诊断：没有它分不清长尾来自哪一层 |

Table: 一条轨迹活着的 800 秒里占着什么，等环境时还剩什么

**结论**：

1. **只有 KV 常常不在，而它决定了十倍的差距**。其余的东西都很便宜，留着就留着。KV 平均 2.6 GB 一条，等环境时最先被挤掉。
2. **丢了的后果不同**。KV 丢了只是慢，重新 prefill 就能回来；沙箱丢了，这条轨迹就作废，跑了十九轮的工作目录没法重建；会话丢了，两者都找不回来。所以沙箱和会话要保证不丢，KV 尽量留。
3. **超时和重试有三套**，在网关、沙箱调度器、样本缓冲里各一套，各自改变样本分布。只看「这一步慢了」，分不出是哪一层（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#五失败怎么处理)）。

> [!NOTE] Java 经验参照：挂起时留下多少状态
>
> 模型生成完要等一个几十秒的外部调用——这是典型的同步阻塞 IO，Java 的办法是异步化：线程还回池子，内存里只留一个很小的 continuation，几千个并发连接也扛得住。这里照搬不了，因为「还回池子」要扔掉的不是一个小对象，而是这条轨迹几百 MB 到 5 GB 的 KV；扔了，下一轮就得把 40K 的上下文整个重新 prefill 一遍。所以本篇的前缀缓存、KV 驻留、KV 卸载到主机内存这几节，本质上都是在回答同一个问题：**挂起的时候留下多少状态**。这是 Java 的异步 IO 不需要面对的取舍——那边的 continuation 小到可以认为免费。

## 三、推理引擎侧

### 1. 前缀缓存：每轮从头算，还是只算新增的

第 $$i$$ 轮的上下文，是前 $$i - 1$$ 轮的全部加上本轮新增。前面那部分的 KV 如果还在，就不用再算，这就是**前缀缓存**（[《vLLM 揭秘》](/deep-dive-into-vllm.html)）。

![前缀缓存命中与不命中，每轮要算多少](/img/in-post/agentic-rollout-prefix-cache-rounds.svg)

**说明**：

- 没有命中：每轮的 prefill 是整个上下文，合计 = 轮数 × 平均上下文 ≈ $$20 \times 20\text{K} = 400\text{K}$$。
- 全部命中：合计 = 最终上下文 $$= 40\text{K}$$。严格说还要少一点，新增的 2K 里有 400 个是模型自己写的，它们的 KV 生成时就有了。

放大到 4000 条轨迹（8B，32 卡，MFU 取 0.5）：

| | 要 prefill 的 token | FLOP | 时间 |
|---|---|---|---|
| 全部命中 | 4000 × 40K = 160 M | 2.6 EFLOP | 160 s |
| 全部重算 | 4000 × 400K = 1.6 B | 26 EFLOP | 1600 s |

Table: 同一批轨迹，前缀缓存命中与否的 prefill 量

单轮 RL 里前缀缓存省显存、几乎不省 FLOP（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)）；多轮里它决定了 prefill 是 160 秒还是 1600 秒。

### 2. KV 逐出：默认配置下几乎不命中

命中的前提是 KV 还在显存里。先看放不放得下：

- 一条轨迹平均 20K 上下文，KV 是 $$20\text{K} \times 128\text{ KiB} = 2.6$$ GB；
- 每张卡的 KV 池按 50 GB 算，放得下 19 条；
- 同时在跑的有 1800 条，每张卡 56 条，要 147 GB，是池子的三倍。

放得下三分之一，命中率是不是就有三分之一？不是。推理引擎用 **LRU**（least recently used）逐出：显存不够时，先扔最久没用的那条。用四条轨迹、三格的池子走一遍：

![LRU 逐出：池子差一格，命中从全中变成全不中](/img/in-post/agentic-rollout-lru-eviction.svg)

**说明**：

- 3 格时，D 来了要逐出一条，最久没用的是 A，而 A 正好是下一个要回来的。A 回来再逐出 B，B 又是下一个。每次都扔掉马上要用的。
- 4 格时四条都放得下，第二圈起全部命中。

真实情况里各条轨迹等环境的时间不同，顺序会乱，命中率不会正好是零。用一个小模拟看趋势（一张卡 50 GB 的池子，每轮上下文加 2K，生成 10 秒，等环境固定 30 秒，或平均 30 秒的指数分布；脚本是 [`prefix_cache_lru.py`](https://github.com/arganzheng/ai-learning-labs/blob/main/rl-post-training-infra/prefix_cache_lru.py)）：

| 每卡的轨迹数 | 56 | 40 | 30 | 20 | 15 | 10 |
|---|---|---|---|---|---|---|
| 命中率，等待固定 30 s | 0 | 0 | 0 | 32% | 79% | 90% |
| 命中率，等待随机、平均 30 s | 6% | 22% | 41% | 76% | 90% | 90% |

Table: 每卡的轨迹数与前缀缓存命中率（模拟；每轮有约一成是新增的，90% 就是上限）

**结论**：本例每卡 56 条，**默认配置下几乎每轮都从头算**，prefill 接近 1600 秒那一头。

### 3. 把 KV 留住：四个方向

| 做法 | 效果 | 代价 |
|---|---|---|
| 把 KV 卸载到主机内存或外部存储（vLLM 的 CPU offload、LMCache、Mooncake store connector） | 等环境时搬出去，下一轮搬回来，不占显存也不用重算 | 每轮搬 2.6 GB，PCIe 单程约 0.1 s，相对 30 s 的等待可以忽略；4.7 TB 摊到 4 台机器，每台约 1.2 TB 主机内存 |
| 减少每张卡上的轨迹 | 降到每卡 20 条以下，命中率明显上升 | 同时在生成的也少了，decode 变慢 |
| 缩短上下文（截断工具输出、压缩历史） | 40K → 15K，KV 和 prefill 一起降 | 改变了任务，训练目标里要包含「学会精简」 |
| 接受重算，多给卡 | prefill 是算力受限，加卡就按比例变快：1600 s 在 64 卡上是 800 s | 卡 |

Table: 留住 KV 的四个方向与代价

第二行看起来最简单，本例里却不划算。把每卡从 56 条降到 20 条：

| 每卡的轨迹 | 同时在生成 | decode | 命中率 | prefill | 合计 |
|---|---|---|---|---|---|
| 56 条 | 14 条 | 530 token/s，60 K 卡·秒 | 6% | 49 K 卡·秒 | 109 K 卡·秒 |
| 20 条 | 约 2.7 条 | 230 token/s，139 K 卡·秒 | 76% | 12 K 卡·秒 | 151 K 卡·秒 |
| 56 条，KV 卸载 | 14 条 | 530 token/s，60 K 卡·秒 | 90% | 5 K 卡·秒 | 65 K 卡·秒 |

Table: 少放轨迹与 KV 卸载，做完同一步各要多少卡·秒（粗估）

少放轨迹省下 37 K 卡·秒的 prefill，decode 却多花 79 K。**KV 卸载**两头都占，所以是推理服务侧的主流做法，取回和重算各要多久见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。

训练里用外挂的 KV 存储要多做一件事：换了权重，外面存的 KV 也要清掉。verl 的 `reset_prefix_cache(reset_connector=True)` 里的 `connector` 就是为它留的。

### 4. 粘性路由：每轮回到同一个实例

KV 在某一张卡的显存里，换一个实例就用不上。所以一条轨迹的每一轮都要回到同一个实例，这叫**粘性路由**（sticky session）。verl 的做法：第一轮选在飞请求最少的实例，把「轨迹 → 实例」记进一张表，之后各轮查表。

实例内部用了 data parallel 时，每个 DP rank 各有一份 KV，同一条轨迹还要固定在同一个 rank 上。verl v0.10.0 的发布说明给的数字是：SWE-bench Pro 上命中率从 0.81 升到 0.86，长会话快 10–15%。这里的命中率比上一节高得多，因为命中率主要看每张卡挂多少条轨迹，不能直接搬到本例。

粘性带来三个问题：

- **负载不均**：选实例时只数「正在生成的请求」，等环境的轨迹不算在内。一个实例可能看起来很空，KV 池里却挂着几十条轨迹，它们一起回来时就挤了。
- **换权重时会丢**：同步时请求被 abort 再重新提交，如果去了别的实例，缓存全丢。verl 的 `separate_async` 打开 `hybrid_rollout.enable_switch` 后，训练卡上的实例加入生成时会清空这张表（`clear_sticky_cache`），是主动放弃缓存来换负载均衡。
- **实例故障**：一个实例挂了，它上面几百条轨迹要在别处全部重新 prefill。[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里用 NIXL 支持弹性增减实例，这是它的代价之一。

### 5. 低并发的 decode：时间花在读 KV 上

每卡 56 条轨迹，只有四分之一在生成（一轮 40 秒里的 10 秒），是 14 条。decode 每出一个 token，要把权重和这 14 条的 KV 都从显存读一遍（[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的 decode 模型）：

- 权重：16 GB；
- KV：$$14 \times 2.6 \approx 37$$ GB；
- 合计 53 GB，按 2 TB/s 的有效带宽是 26 毫秒，出 14 个 token，即**每卡 530 token/s**。

单轮 RL 的同一张卡是 2600 token/s，这里只有五分之一。一轮 400 个 token 用 10.5 秒，与前面假设的 10 秒对得上。

每步读的字节里 KV 占七成，瓶颈从读权重变成了读 KV。所以能缩小 KV 的办法（MLA、KV 量化）在这里的收益比单轮 RL 大得多。

### 6. PD 分离：不让 prefill 打断 decode

重新 prefill 还有一个影响：打断别人。一次 20K 的 prefill 是 $$2 \times 8 \times 10^9 \times 20\text{K} = 3.2 \times 10^{14}$$ FLOP，MFU 0.5 时要 0.65 秒，而 decode 一步只要 26 毫秒。

![prefill 与 decode 混在一起，和拆到两组卡](/img/in-post/agentic-rollout-pd-disaggregation.svg)

**说明**：

- 混在一张卡上，一次 prefill 让正在生成的 14 条都停 0.65 秒。每卡 56 条、每 40 秒一轮，平均每秒有 1.4 次这样的 prefill。
- chunked prefill 把它切成小块，和 decode 拼在同一步里。停顿没了，每一步变长，总量不变。
- **PD 分离**：prefill 放到一组卡（P），decode 放到另一组（D），P 算完把 KV 传过去。原理和 KV 传输见[《PD 分离》](/prefill-decode-disaggregation.html)。

线上服务做 PD 分离是为了延迟目标，rollout 里没有用户在等，用它的理由是**长尾**：一步要等最慢的轨迹，decode 被反复打断的往往正是最长的那几条。GLM-5 的 RL（arXiv 2602.15763，3.6.2 节）因此在 rollout 上用了 PD 分离，同时用 FP8 和 MTP（multi-token prediction）缩短长轨迹的完成时间。

P 和 D 各给多少卡，按两边的时间分：

| 命中率 | prefill : decode | P : D |
|---|---|---|
| 几乎不命中 | 1600 s : 1880 s | 约 1 : 1.2 |
| 全部命中 | 160 s : 1880 s | 约 1 : 12 |

Table: 本例里 P 与 D 的卡数比随命中率变化

命中率越高，P 越不需要，拆开就越不划算。先把 KV 留住，再考虑 PD 分离。

> [!NOTE] verl v0.10.0 的 PD 分离支持到哪一步
>
> 一个 PD 副本由 N 个 P 引擎和 M 个 D 引擎组成，用 `rollout.disaggregation.enabled`、`prefill_replicas`、`decode_replicas` 配置，KV 经 NIXL 或 Mooncake 传（`docs/advance/vllm_multi_pd.md`）。限制有四条：
>
> - 整组要在一台机器内，rollout 的 DP 和 PP 都是 1；
> - 粘性只到 P：同一条轨迹回到同一个 P；D 由 P 轮流选，还不看负载和缓存；
> - 中断请求、单独释放 KV 这两条路径没有为 PD 重做，换权重前要先等 P 排空；
> - 文档写明不承诺在 SWE 类任务上变快，对比时两边的 batch token 预算和显存比例要一致。

### 7. 两种接口：token 进出，还是 messages 进出

| 接口 | 谁维护 token 序列 | 适合 | 代价 |
|---|---|---|---|
| token in / token out：`generate(prompt_ids, sampling_params)` | agent loop | 自己写的 agent，verl 内置的 tool agent loop 走这条 | 要自己拼接、记 mask 和 logprob |
| OpenAI 兼容的 chat completion：messages 进、文本出 | 服务侧的网关 | 接现成的 agent（Claude Code、mini-SWE-agent、OpenHands），它们不会给你 token id | 网关要记下每次请求实际用的 token 与 logprob，事后拼成训练样本 |

Table: 推理服务的两种接口

推理引擎都以**服务**形态存在（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的 server 模式）。第二种接口怎样重建轨迹，见[《沙箱与环境服务》的「黑盒 agent 与网关」](/sandboxes-and-environment-services-building-and-running-thousands.html#2-黑盒-agent-与网关拼出训练用的轨迹)。

## 四、GPU 账：32 张卡要算多久

### 1. 要多少秒，要多少卡

目标是 30 分钟做完这一步 rollout。一条轨迹的墙钟是 $$20 \times (10 + 30) = 800$$ 秒。

| 量 | 怎么算 | 结果 |
|---|---|---|
| 同时在跑的轨迹 | 4000 条 × 800 s / 1800 s | 约 1800 条，每卡 56 条 |
| 同时在生成的请求 | 56 × (10 / 40) | 每卡 14 条 |
| 要生成的 token | 4000 × 20 × 400 | 32 M |
| decode 时间 | 32 M / (32 卡 × 530 token/s) | 约 1880 s |
| prefill 时间 | 全部命中到全部重算 | 160–1600 s |
| 前后相加 | | 2040–3480 s |

Table: 一步 rollout 在 32 张卡上的账

**结论**：

- **瓶颈在 GPU，不在环境**。光 decode 就超过 30 分钟。chunked prefill 让两者混跑，能重叠一部分，但 decode 一项已经超了。
- 要在 30 分钟内做完，按比例放大是 **36–62 张卡**（每卡仍挂 56 条，同时在跑的轨迹要相应增加）。命中率决定落在哪一头。
- 本例的 prefill 与 decode 同量级，不再是单轮 RL 那样 decode 独大。

GPU 空等环境，主要出现在**同步形态的收尾**：别的轨迹都做完了，只剩几条在等很慢的测试。异步形态下没有这个收尾，rollout 卡一直有活（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#六长尾与调度)）。

### 2. 训练侧：过 160M 个 token，八成没有梯度

训练要过的是整条轨迹：4000 × 40K = 160M 个 token，八成是环境写的。

$$
10N \times 160\text{M} = 10 \times 8 \times 10^9 \times 1.6 \times 10^8 = 12.8 \text{ EFLOP}
$$

其中 $$6N$$ 是前向加反向，$$2N$$ 是参考模型，$$2N$$ 是重算旧策略。32 张卡、MFU 0.4，约 1010 秒。它是单轮 8B 推理场景（同口径 5.7 EFLOP）的两倍多。

于是 rollout 卡与训练卡的配比是 2040–3480 秒对 1010 秒，即 **2 : 1 到 3.4 : 1**。命中率越低，越要往 rollout 侧挪。如果用生成式 RM 评判，还要再加一份 GPU（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#3-三种-reward一条通路)）。

### 3. 换一种任务，哪些数会变

「每轮都跑 30 秒测试」是偏重的假设。代码 agent 的多数轮次是读文件、改文件，不到一秒就回来。换成 20 轮里 5 轮跑测试、15 轮各 1 秒，重算一遍：

| | 每轮都跑测试 | 5 轮测试 + 15 轮轻操作 |
|---|---|---|
| 一条轨迹的墙钟 | 800 s | 200 + 150 + 15 = 365 s |
| 同时在跑的轨迹 | 1800 条，每卡 56 条 | 约 810 条，每卡 25 条 |
| 同时在生成 | 每卡 14 条 | 每卡 14 条 |
| 要留的 KV | 每卡 147 GB | 每卡 66 GB |
| 命中率（同一个模拟） | 约 0–6% | 约 47% |
| decode | 1880 s | 1880 s |
| prefill | 约 1600 s | 约 850 s |
| 30 分钟要的卡 | 约 62 张 | 约 49 张 |

Table: 两种任务下的 GPU 账

**结论**：

- **同时在生成的条数不变**。它只由「要生成多少 token、多久做完」决定，与等环境多久无关，所以 decode 的账也不变。
- **等环境的时间改变的是挂着多少条轨迹**，也就是要留多少 KV，从而改变命中率和 prefill。环境越慢，GPU 侧的 prefill 越多。
- 生产数据更接近右边这一列，甚至更偏：Amazon 的 Sandman 抽样里，沙箱 74%–91% 的时间在等模型（arXiv 2610.39711）。估自己的任务时，先量出每轮环境耗时的分布，再套这张表。

## 五、verl 的 agent loop

### 1. 组件落点

| 组件 | 路径（除注明外在 `verl/` 下） | 说明 |
|---|---|---|
| `AgentLoopBase` / `run()` | `experimental/agent_loop/agent_loop.py` | 用户实现；返回 `AgentLoopOutput`（`prompt_ids`、`response_ids`、`response_mask` 等） |
| 内置 loop | 同目录的 `single_turn_agent_loop.py`、`tool_agent_loop.py` | 单轮；多轮工具调用，由 `tool_parser` 解析 `<tool_call>` |
| `AgentLoopManager` / `Worker` | `agent_loop.py`；v1 在 `trainer/ppo/v1/agent_loop_tq.py` | manager 切 batch，worker 起协程；v1 版把输出直接写进 TransferQueue |
| `LLMServerClient` | `workers/rollout/llm_server.py`、`router.py` | 第一轮选最空的实例，之后粘住（`GlobalRequestLoadBalancer`）；`FullyAsyncLLMServerClient` 在 abort 后自动重提 |
| `vLLMHttpServer` / `SGLangHttpServer` | `workers/rollout/` 下的 `vllm_rollout/vllm_async_server.py`、`sglang_rollout/async_sglang_server.py` | `generate`（token 进出，Ray 调用）与引擎自带的 OpenAI 兼容接口 |
| Continuous Token | `utils/tokenizer/continuous_token_wiring.py` | 轮边界的 builder，按模型家族选 |
| 工具 | `tools/` | 配置与生命周期见[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#5-接到-verl内置-loop-每次调用都新建和释放) |
| `RewardLoopManager` | `experimental/reward_loop/` | 见[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#3-三种-reward一条通路) |
| uni-agent | 独立仓库 `verl-project/uni-agent` | 网关、会话记录、轨迹重建 |

Table: agent rollout 各组件在 verl 源码中的位置

两个默认值在代码任务里通常要改：工具输出超过 `max_tool_response_length`（默认 256 个字符）会被截断，本例的 1600 个 token 必须先把它调大；一轮里最多执行 `max_parallel_calls`（默认 1）个调用。

### 2. 一条轨迹在 v1 里的路

```mermaid
%% 图：一条轨迹在 verl v1 里的路：中间的循环是 Agent 特有的部分
flowchart TB
    T["driver：trainer._add_batch_to_generate"] --> M["driver：AgentLoopManagerTQ 取 prompt"] --> G
    subgraph W["AgentLoopWorkerTQ（CPU 侧 Ray actor）：每条轨迹一个 AgentLoopBase.run() 协程"]
        direction TB
        G["<b>第 i 轮生成</b><br/>• llm_client.generate(prompt_ids)"]
        P["<b>解析工具调用</b><br/>• tool_parser"]
        A["<b>追加 token</b><br/>• 只编码新增的 tool 消息<br/>• 补上轮边界后拼接"]
        R["<b>结束：AgentLoopOutput</b><br/>• 逐 token 的 response_mask、logprob<br/>• extra_fields：min / max_global_steps、tool_rewards<br/>• reward loop 打分"]
        Q["<b>写 TransferQueue</b><br/>• key：{uid}_{session}_{index}<br/>• tag：status=success"]
    end
    S["<b>推理实例（GPU）</b><br/>• vLLMHttpServer → vLLM engine<br/>• 前缀缓存命中或重算"]
    X["<b>沙箱 / 工具服务（CPU 集群）</b><br/>• tool.execute 经 HTTP 调用"]
    G -->|粘性| S
    S --> P
    P -->|有工具调用| X
    X --> A
    A -->|下一轮| G
    P -->|无工具调用 / 到轮数上限| R
    R --> Q
    Q --> F["组内 G 条都结束：组 uid 的 tag 置 status=finished"] --> B["driver：ReplayBuffer 看到组终态"] --> TR["driver：trainer 取 batch → 训练"]
```

**说明**：

- 图中间的循环是 Agent 特有的：生成、解析、执行、追加。其余部分与单轮 RL 相同。
- 推理引擎、缓冲、训练器都不知道这是一条多轮轨迹。**Agent RL 对基础设施的新要求全部落在 rollout 一侧**，系统形态、显存换手、权重同步、异步的机制原样适用。
- 权重同步时，正在生成的那一轮可以中断再续接（`FullyAsyncLLMServerClient` 在 `generate` 内部完成，agent loop 感觉不到）；沙箱正在执行时不行（[《沙箱与环境服务》](/sandboxes-and-environment-services-building-and-running-thousands.html#3-沙箱执行中不能中断)）。

### 3. 多模态：环境返回截图

VLM（vision-language model，视觉语言模型）的 Agent 操作网页或图形界面，环境返回的是**图像**。在这条路上多两样：

- 图像进上下文前要过 vision encoder。换权重后，除了前缀缓存，还要清 `reset_mm_cache`、`reset_encoder_cache` 两份缓存；
- 一张截图几百到上千个 token，上下文涨得更快，KV 更留不住。

系统结构不变，账更重。

## 六、本文小结

### 1. 要点回顾

- Agent RL 的一条样本是一条几十轮、几万 token 的轨迹。八成 token 来自环境，`response_mask = 0`，不进 loss，但前向和反向都要经过。
- **token 连续性**：只编码新增的消息，直接拼 id，不把旧的解码再编码；轮边界按模型家族补。
- 等环境的 30 秒里，只有 KV 常常不在。KV 在，每轮只算新增的；不在，整个上下文从头算，差十倍。
- 每卡 56 条轨迹要 147 GB 的 KV，池子只有 50 GB。LRU 总是先扔下一个要回来的，所以默认配置下几乎不命中。主要出路是把 KV 卸载到主机内存；少放轨迹会让 decode 变慢，本例里得不偿失。
- 粘性路由是命中的前提，也带来负载不均。低并发加长上下文让 decode 降到每卡 530 token/s，是单轮的五分之一。PD 分离解决的是 prefill 打断 decode，命中率越高越不需要。
- 32 张卡做这一步 rollout 要 2040–3480 秒，30 分钟内做完要 36–62 张；训练侧 12.8 EFLOP，约 1010 秒。
- 等环境多久不影响同时在生成的条数，只影响挂着多少条轨迹，也就是要留多少 KV。

### 2. 速查表

| 量 | 怎么算 |
|---|---|
| 同时在跑的轨迹 | $$B \cdot G \cdot$$ 轨迹墙钟 / 目标时间 |
| 同时在生成 | 在跑的轨迹 × (生成时间 / 一轮时间) |
| prefill，全部命中 | $$B \cdot G \cdot$$ 最终上下文 |
| prefill，全部重算 | $$B \cdot G \cdot$$ 轮数 × 平均上下文，约十倍 |
| 要留的 KV | 在跑的轨迹 × 平均上下文 × 每 token 的 KV；超过池子后，LRU 的命中率很快掉到接近零 |
| decode 每步读的字节 | 权重 + 同时在生成 × 上下文 × 每 token 的 KV |
| rollout 卡 : 训练卡 | 生成与 prefill 的时间 : 训练时间（本例 2 : 1 到 3.4 : 1） |

Table: Agent rollout 的 GPU 账速查

**落地顺序**：

1. 用 verl 的 `tool_agent_loop` 接一个最小的工具（`execute` 里跑 `python -c`），8 张卡、小模型，先跑通几十步多轮 RL。
2. 量每轮环境耗时的分布，算出每张卡会挂多少条轨迹、要多少 KV，和 KV 池比一下。
3. 看前缀缓存命中率：把 `rollout.disable_log_stats` 设成 `False`，看 vLLM 日志里周期打印的 prefix cache hit rate，或 Prometheus 的 `vllm:prefix_cache_hits` 除以 `vllm:prefix_cache_queries`。
4. 把在跑的轨迹数翻倍，看命中率掉多少、prefill 时间涨多少，对照第三章第 2 节的表。
5. 命中率低就先加 KV 卸载；命中率上来之后，长轨迹仍被 prefill 打断，再试 PD 分离。

## 七、自测

1. 模型写出的 `"}` 和换行是两个 token，解码成文本再编码后变成了一个。训练会出什么问题？

   <details markdown="1"><summary>答案</summary>

   序列少了一个位置，采样时逐位置记下的 logprob 从这里起全部错位；训练看到的 token 序列也不是模型当时写的。正确做法是保留原来的 id，只编码新增的 tool 消息再拼上去。

   </details>

2. 一条 20 轮、最终 40K token 的轨迹，前缀缓存全部命中与全部重算，各要 prefill 多少 token？实际由什么决定？

   <details markdown="1"><summary>答案</summary>

   全部命中只算每轮新增的，合计约 40K；全部重算是每轮整个上下文，约 20 × 20K = 400K，十倍。实际由 KV 能否留到下一轮决定：每卡的轨迹数 × 平均上下文 × 每 token 的 KV 超过池子以后，LRU 的命中率很快接近零。

   </details>

3. KV 池放得下三分之一的轨迹，命中率为什么不是三分之一？

   <details markdown="1"><summary>答案</summary>

   各条轨迹轮流回来，LRU 先扔最久没用的，而最久没用的正是下一个要回来的，所以每次都扔掉马上要用的。只有池子放得下几乎全部轨迹时，命中率才上来。

   </details>

4. 为什么「低并发 + 长上下文」让每卡的 decode 降到单轮 RL 的五分之一？

   <details markdown="1"><summary>答案</summary>

   每步要读权重加上所有在生成的请求的 KV。平均上下文 20K 时 KV 占七成，而同时在生成的只有 14 条（单轮 RL 是 92 条）：每步读 53 GB、26 毫秒，只出 14 个 token，即 530 token/s，单轮是 2600。

   </details>

5. 环境从平均 30 秒变成平均 8 秒，decode 的秒数和 prefill 的秒数各怎样变？

   <details markdown="1"><summary>答案</summary>

   decode 不变：要生成的 token 和完成时间没变，同时在生成的条数就不变。prefill 下降：轨迹更快做完，每卡挂着的从 56 条降到约 25 条，要留的 KV 少了，命中率从接近 0 升到约一半。

   </details>

[^q0]: 等环境的时候 GPU 去算别的轨迹，所以并不闲。约 1800 条轨迹同时在跑，每卡 14 条在生成，每条带着平均 20K 的上下文，decode 只有每卡 530 token/s，32 张卡要约 1880 秒。另加 prefill：每轮的上下文如果从头算是 1600 秒，只算新增的是 160 秒；KV 在等环境的 30 秒里被逐出，默认配置下接近前者。合计 2040–3480 秒，30 分钟内做完要 36–62 张卡。训练侧还要过 160M 个 token，八成来自环境、没有梯度。详见[第三章](#三推理引擎侧)、[第四章](#四gpu-账32-张卡要算多久)。
[^q1]: 先让同一条轨迹每轮回到同一个实例（粘性路由），否则缓存用不上；再把 KV 留住，主要办法是等环境时卸载到主机内存，下一轮搬回来，本例能把总量从 109 K 卡·秒降到 65 K；缩小 KV 的办法（MLA、KV 量化）在这里收益也更大；prefill 仍然打断 decode 时，再考虑 PD 分离。详见[第三章](#三推理引擎侧)。
