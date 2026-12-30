---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（09）：Agentic rollout——多轮、工具、沙箱与环境服务"
subtitle: "Agentic Rollout: Multi-Turn Trajectories, Tools, Sandboxes and Environment Services"
tags: [RL, verl, Agent, vLLM, Kubernetes, AI, AI-Infra]
catalog: true
updated: 2026-12-29
---

> **更新 @2026-12-29**：源码与配置换成 verl v0.10.0、vLLM v0.35.0。与旧版本差别最大的两处：多轮 token 拼接只剩 Continuous Token 一条路径（v0.9.0 里默认关闭），启动时还会对照 chat template 检查一遍；无状态的工具可以直接写成一个 Python 函数，不必继承 `BaseTool`。

前面各篇的 rollout 是一件事：推理引擎批量生成。Agent 训练里它变成了一个分布式系统：模型生成一段，解析出工具调用，某个容器里跑一次测试（几十秒），结果追加进上下文，再生成——重复二十轮；同一时刻几千条这样的轨迹在跑，每条占着一个有状态的沙箱；reward 不是一个规则函数，是"测试通过了几个"。500 个代码任务 × $$G = 8$$ × 20 轮是 **8 万次容器执行**，每次 30 秒就是 **670 个 CPU·小时**——与模型侧这一步的二三十个 GPU·小时按价格算是同一量级；要在 30 分钟内跑完，需要 **1300 到 1800 个并发沙箱**，取决于沙箱能否在两轮之间释放。

GPU 这一侧并不闲。同一时刻约 1800 条轨迹在跑，其中四分之一在生成，摊到 32 张卡每张只有 14 条，每条又带着几万 token 的上下文，每卡每秒只出 530 个 token：**光 decode 就要约 1880 秒，32 张卡在 30 分钟里做不完**。再加上 **prefill 可能和 decode 一样贵**——一条轨迹二十轮、上下文涨到 40K，如果每轮都把整个上下文重新 prefill，8B 模型这一步的 prefill 是 26 EFLOP、1600 秒；有完美的前缀缓存它是 160 秒。两者之间差十倍，决定因素是**几千条轨迹的 KV 有多少能在两轮之间留在显存里**——而按[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的账，留不下多少。

这一篇讨论 rollout 变成"模型与环境交替"之后系统的变化：

1. agent loop 的结构与 token 连续性问题；
2. 推理引擎侧的前缀缓存、KV 驻留与粘性路由；
3. 沙箱集群——容器的启动、状态、并发、隔离，以及它与 GPU 集群的配比；
4. 环境与 reward 的服务化（把 Claude Code、mini-SWE-agent 一类现成的 harness 直接接进 RL）；
5. 环境耗时方差带来的长尾与调度；
6. 最后把环境的账加进前面的 GPU 账。

它是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的最强动机：环境耗时的方差比生成长度的方差大一个量级，同步形态在这里基本不可用。

本篇的核心问题：

> **500 个代码任务 × $$G = 8$$ × 20 轮，每轮跑一次几十秒的测试。一步 rollout 要多少次容器执行、多少 CPU·小时、并发多少个沙箱才能在 30 分钟内完成？[^q0] GPU 这一侧在这 30 分钟里做了什么？[^q1]**

版本：verl v0.10.0（`verl/experimental/agent_loop/`、`verl/trainer/ppo/v1/agent_loop_tq.py`、`docs/advance/agent_loop.rst`、`reward_loop.rst`、uni-agent）、vLLM v0.35.0 的前缀缓存与 OpenAI 兼容接口。算法侧（Agent RL 的 mask、奖励、轨迹级优势）在[《后训练》的《Agent RL》](/agentic-rl-tool-use-environments-and-trajectories.html)，本篇只用它的结论：轨迹是样本，环境 token 不进 loss。

## 一、总览

本文**先拆参与者，再看它们合起来的问题**：第二章是串起一切的 agent loop，一条轨迹怎样一轮轮生成；第三到第五章是轨迹经过的三个地方，推理引擎、沙箱集群、环境与 reward 服务，各自要为多轮交互改什么；第六章是三者合起来才出现的长尾，以及超时、重试、丢弃怎样筛样本；第七章把环境加进账本，算 CPU·小时、沙箱并发与 GPU 的配比；第八章看 verl 怎样把这些落到代码里。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：agent loop 串起推理引擎、沙箱和环境服务，再看长尾、算账、落到 verl
flowchart TB
    C2["<b>agent loop 的结构（第二章）</b><br/>• 一条轨迹的几十轮<br/>• token 连续性<br/>• 每条轨迹一个协程"]
    subgraph PARTS["轨迹经过的三处（第三至五章）"]
        direction TB
        C3["<b>推理引擎侧（第三章）</b><br/>• 前缀缓存与 KV 驻留<br/>• 粘性路由<br/>• 低并发的 decode"]
        C4["<b>沙箱集群（第四章）</b><br/>• 一次执行的成本<br/>• 隔离与安全<br/>• 并发、配比与冷启动"]
        C5["<b>环境与 reward 的服务化（第五章）</b><br/>• 为什么是服务<br/>• 黑盒 agent 与网关<br/>• 三种 reward，一条通路"]
        C3 -- "再执行工具：沙箱" --> C4
        C4 -- "环境和判分做成服务" --> C5
    end
    subgraph WHOLE["三者合起来的问题（第六、七章）"]
        direction TB
        C6["<b>长尾与调度（第六章）</b><br/>• 环境方差<br/>• 轨迹级的超时、重试与丢弃<br/>• 部分 rollout：沙箱执行中不能中断"]
        C7["<b>环境账与 GPU 账（第七章）</b><br/>• 把环境加进账本<br/>• CPU 池与 GPU 池的配比"]
        C6 -- "长尾和配比各花多少钱" --> C7
    end
    C8["<b>verl 的实现（第八章）</b><br/>• 组件落点<br/>• 一条轨迹在 v1 里的路"]
    C2 -- "每轮先生成：推理引擎" --> C3
    C5 -- "三处耗时叠加出的长尾" --> C6
    C7 -- "落到 verl 的代码" --> C8
    classDef loop fill:#e3f2fd,stroke:#1565c0;
    classDef parts fill:#fff8e1,stroke:#f9a825;
    classDef whole fill:#e8f5e9,stroke:#2e7d32;
    classDef code fill:#f5f5f5,stroke:#616161;
    class C2 loop;
    class C3,C4,C5 parts;
    class C6,C7 whole;
    class C8 code;
```

**说明**：

- **agent loop 的结构**：一条轨迹是「生成 → 解析工具调用 → 执行 → 追加」重复几十轮，token 要前后连续，每条轨迹由一个协程驱动（[第二章](#二agent-loop-的结构)）。
- **推理引擎侧**：多轮下 prefill 的量取决于前缀缓存能否命中、KV 能否在等环境时留住；同一条轨迹要路由回同一个实例（[第三章](#三推理引擎侧)）。
- **沙箱集群**：每次工具执行占一个容器几十秒，要解决隔离、并发、配比和冷启动（[第四章](#四沙箱集群)）。
- **环境与 reward 的服务化**：环境和 reward 做成独立服务，经网关接入黑盒 agent，三种 reward 走同一条通路（[第五章](#五环境与-reward-的服务化)）。
- **长尾与调度**：环境耗时方差大，超时、重试、丢弃在各层各有一套，会改变样本分布；部分 rollout 可以切在一轮生成的中间或两轮之间，沙箱执行中不行（[第六章](#六长尾与调度)）。
- **环境账与 GPU 账**：在 FLOP、字节、秒三本账之外加一本环境账，算出沙箱并发和 CPU 池与 GPU 池的配比（[第七章](#七环境账与-gpu-账)）。
- **verl 的实现**：AgentLoop、LLMServerClient、RewardLoop 等组件在 verl 里的位置，以及一条轨迹在 v1 里经过的路（[第八章](#八verl-的实现)）。

下图是一条轨迹在这几处之间的往返：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一条 agent 轨迹：推理引擎与沙箱交替，GPU 与 CPU 互相等待
flowchart TB
    subgraph LOOP["一条 agent 轨迹（重复 20 轮）"]
        direction TB
        L1["<b>推理引擎（GPU）</b><br/>生成一段，含 tool_call"] --> L2["解析工具调用"] --> L3["<b>沙箱容器（CPU）</b><br/>• 跑测试 / 执行命令<br/>• 几十秒，占着一个有状态的环境"] --> L4["结果追加进上下文"] --> L1
    end
    LOOP --> RW["<b>环境服务</b><br/>判分（跑测试 / 比对）→ reward → 训练器"]
    N["<b>几千条轨迹同时在跑</b><br/>• GPU 在等沙箱时空着，沙箱在等 GPU 时空着<br/>• 最慢的那条决定这一步何时结束（第六章）"] -.-> LOOP
```


### 1. 一步 rollout 要跑多少次测试

500 任务 × $$G = 8$$ = 4000 条轨迹，每条 20 轮，每轮：模型生成约 400 token（约 10 秒的 decode 延迟）→ 测试执行 30 秒 → 返回约 1600 token 的输出。8B 模型、32 张 H100 做 rollout。

| 环境侧的量 | 怎么算 | 结果 |
|---|---|---|
| 容器执行次数 | 4000 条轨迹 × 20 轮 | 80,000 次 |
| 环境 CPU 时间 | 80,000 × 30 s | 2.4 M CPU·s = 667 CPU·小时（按每次执行 1 核算；测试常吃 2–4 核，则 1300–2700） |
| 一条轨迹的墙钟 | 20 × (10 + 30) s | 约 800 s（不排队） |
| 30 分钟内完成所需的沙箱并发 | 有状态沙箱（整条轨迹占着）：4000 × 800 s / 1800 s<br/>两轮之间可释放（快照 / 无状态）：80,000 × 30 s / 1800 s | 约 1800 个<br/>约 1300 个 |
| 机器 | 1800 个沙箱 × 2 vCPU × 4 GB | 约 45 台 80 核 / 320 GB 的 CPU 机器（内存留一倍余量）——与 4 台 8 卡 GPU 机器并列 |

Table: 4000 条轨迹 × 20 轮的环境侧账

| GPU 侧的量（32 卡） | 怎么算 | 结果 |
|---|---|---|
| 生成 token | 4000 × 20 × 400 | 32 M |
| 同时在跑的轨迹 | 4000 条 × 800 s / 1800 s | 约 1800 条 → 每卡 56 条 |
| 同时在生成的请求 | 每卡 56 条 × (10 / 40) | 每卡 14 条 |
| decode 时间 | 32 M / (32 卡 × 约 530 token/s，[第三章第 4 节](#4-低并发的-decode)) | 约 1880 s——已经超过 30 分钟 |
| prefill（前缀缓存全命中） | Σ 新增 token = 4000 × 40 K = 160 M → 2.6 EFLOP | 160 s |
| prefill（全部重算） | Σ 每轮整个上下文 = 4000 × 20 × 20 K（平均）= 1.6 B → 26 EFLOP | 1600 s |
| prefill（实际） | 由 KV 驻留决定 | 落在上面两者之间 |
| 训练要过的 token | 4000 × 40 K | 160 M（八成是环境的，不进 loss，但要过前向加反向） |

Table: 同一步在 GPU 侧（32 卡）的账

**结论**：

- **环境是第三个池**：Agent RL 的集群里 GPU 旁边有一个与之匹配的 CPU 集群，规模按"沙箱并发数"配，它是配比里的新变量；同步形态下，一步收尾时 GPU 空等的原因从"等最长的回答"变成"等最慢的测试"。
- **30 分钟的目标下，瓶颈在 GPU，不在环境**：decode 1880 秒加 prefill 160–1600 秒，前后相加是 2040–3480 秒，32 张卡做不完，要 36–62 张。chunked prefill 让两者混跑能重叠一部分，但单 decode 一项就已经超了。
- **GPU 侧的账从 decode 主导变成 prefill 与 decode 并列**，且 prefill 的量取决于 KV 能否跨轮驻留——32 张卡的 KV 池约 1.6 TB，1800 条在跑的轨迹平均 20K 上下文，要 4.7 TB，大部分轮次的 KV 会在等环境的 30 秒里被逐出，重新 prefill 是常态。
- **异步是必需**：一条轨迹 800 秒，最慢的（测试超时、重试）几千秒，环境耗时的长尾占比 $$f$$ 轻易到 0.8 以上——[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的表里共置同步在这一行是 3000 秒对 600 秒。

### 2. 从批量生成到分布式系统

| 单轮 RL 的 rollout | Agent RL 的 rollout |
|---|---|
| 推理引擎 generate(prompts) → 回答 | agent loop：generate → 解析工具调用 → 环境执行 → 追加 → generate … |
| 一条样本 = 一次生成 | 一条样本 = 一条几十轮的轨迹（几万 token，八成来自环境） |
| 时间由回答长度决定 | 时间由环境耗时 × 轮数决定，方差大一个量级 |
| KV 用完即弃 | KV 要跨轮复用（前缀缓存），否则 prefill 二次增长 |
| reward = 规则 / RM | reward = 测试结果 / 环境状态 / 生成式评判，本身是服务 |
| 参与者：推理引擎 | 参与者：推理引擎 · agent loop worker · 工具网关 · 沙箱集群 · reward 服务 · 样本缓冲 |

Table: 单轮 RL 与 Agent RL 的 rollout 对照

### 3. 一条轨迹活着的 800 秒里，各处住着什么

单轮 RL 的一条样本只在推理引擎里有东西；Agent RL 的一条轨迹活着的那 800 秒里，同时在三个地方占着资源。下面这张表的第四列是本篇全部数字的来源：**哪些东西在等环境的那 30 秒里还留着，哪些被收走了**。

| 对象 | 在哪一侧 | 活多久 | 等环境的 30 秒里还在不在 | 谁在等它 |
|---|---|---|---|---|
| 轨迹的上下文 token（最终涨到 40K） | agent loop worker 的内存（CPU） | 整条轨迹 | 在，几十 KB 而已 | — |
| 轨迹的 KV | 推理引擎的 KV 池 | 理想情况整条轨迹，实际按逐出策略 | **常常不在**——1800 条在跑的轨迹平均 20K 上下文，要 4.7 TB，32 卡的池只有约 1.6 TB | 下一轮的 prefill：不在就要重算整个上下文 |
| 沙箱容器与它的文件系统状态 | CPU 集群 | 整条轨迹（有状态）或一次执行（无状态 / 快照） | 在，而且正是它在干活 | 轨迹的下一轮 |
| 工具网关里的会话 | 网关进程 | 整条轨迹 | 在 | 粘性路由要靠它找回同一个沙箱与同一个推理实例 |
| `AgentLoopBase.run()` 的协程 | agent loop worker（Ray actor，CPU 进程） | 整条轨迹 | 在，但挂在 `await` 上 | 几千条轨迹是几千个协程，几十个进程扛着 |
| 一次工具调用的中间结果 | 沙箱 → 网关 → worker | 一轮 | 本轮结束即丢 | — |
| reward 判分任务 | reward 服务（跑测试或比对） | 轨迹结束后一次 | 还没开始 | 训练器 |
| 轨迹级的 mask（哪些位置是环境写的） | agent loop worker | 整条轨迹到训练结束 | 在 | 训练的 loss：八成位置不进 loss，但要过前向与反向 |
| 各层的超时 / 重试 / 丢弃计数 | 网关、沙箱调度器、replay buffer 各一套 | 整个作业 | 在 | 诊断：没有它就分不清长尾来自哪一层 |

Table: 一条 agent 轨迹活着时，三个地方各住着什么、等环境时还剩什么

**结论**：

1. **只有一行是「常常不在」的，而它决定了十倍的差距**。轨迹的上下文、沙箱状态、会话、协程都很便宜，留着就留着；唯一贵的是 KV，而它恰好是等环境时最先被逐出的——于是 prefill 在 160 秒与 1600 秒之间的位置，完全由这一行说了算（[第三章](#三推理引擎侧)）。
2. **状态分散在三个地方，而它们的失效后果不同**：KV 丢了只是慢（重 prefill），沙箱状态丢了这条轨迹就废了（跑了十九轮的工作目录没法重建），会话丢了则两者都找不回来。所以沙箱与会话要做持久与粘性，KV 只需要「尽量留」。
3. **最后一行是三份而不是一份**。超时和重试在网关、沙箱调度器、样本缓冲三层各有一套策略，各自改变样本分布——[第六章](#六长尾与调度)把它们列成一张表，因为只看总的「这一步慢了」分不出是哪一层在筛。

> [!NOTE] Java 经验参照：挂起时留下多少状态
>
> 模型生成完要等一个几十秒的外部调用——这是典型的同步阻塞 IO，Java 的办法是异步化：线程还回池子，内存里只留一个很小的 continuation，几千个并发连接也扛得住。这里照搬不了，因为「还回池子」要扔掉的不是一个小对象，而是这条轨迹几百 MB 到 5 GB 的 KV；扔了，下一轮就得把 40K 的上下文整个重新 prefill 一遍。所以本篇的前缀缓存、KV 驻留、KV 卸载到主机内存这几节，本质上都是在回答同一个问题：**挂起的时候留下多少状态**。这是 Java 的异步 IO 不需要面对的取舍——那边的 continuation 小到可以认为免费。

### 4. 本文的章节安排

| 章 | 内容 | 回答的问题 |
|---|---|---|
| 二 | agent loop 的结构 | 一条轨迹怎样生成，mask、token 连续性、轨迹级样本 |
| 三 | 推理引擎侧 | 前缀缓存与 KV 驻留、粘性路由、低并发 decode、接口形态 |
| 四 | 沙箱集群 | 容器的启动 / 状态 / 隔离 / 并发，与 GPU 的配比 |
| 五 | 环境与 reward 的服务化 | 网关、黑盒 agent、三种 reward 形态怎样进同一条通路 |
| 六 | 长尾与调度 | 环境方差、超时 / 重试 / 丢弃、部分 rollout 能切在哪 |
| 七 | 环境账与 GPU 账 | 把 CPU·小时与沙箱并发加进账本 |
| 八 | verl 的实现 | AgentLoop、LLMServerClient、RewardLoop、uni-agent |
| 九 | 小结 | 要点、速查表、下一篇 |
| 十 | 自测 | 5 道题，答案折叠在题后 |

Table: 本文的章节安排

## 二、agent loop 的结构

### 1. 一条轨迹

| 轮 | 上下文 | 模型生成 | 解析出的工具调用 | 沙箱执行 | 追加 |
|---|---|---|---|---|---|
| 1 | prompt（任务描述 + 仓库信息，~2K） | 思考 + 工具调用，~400 | `run_tests(...)` | 30 s | 输出 ~1600 token |
| 2 | 4K | ~400 | `edit_file(...)` | 0.1 s | ~100 |
| 3 | 4.5K | ~400 | `run_tests` | 30 s | ~1600 |
| … | … | … | … | … | … |
| 20 | ~40K | "任务完成" | — | — | 结束 |

Table: 一条 20 轮的轨迹

reward 在轨迹结束后算：最后一次测试通过的比例 / 是否全部通过 → 0 或 1（或分数）。

轨迹是**一条样本**：`prompt_ids`（首轮的 prompt）、`response_ids`（之后全部 token，模型生成的与环境返回的交错）、`response_mask`（1 = 模型生成、0 = 环境返回）。训练时 loss 只算 mask = 1 的位置，但前向与反向要过全部位置——[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)算过，每个有效训练 token 的代价是单轮的约 5 倍。GRPO 的组是同一任务的 $$G$$ 条轨迹，优势按组内归一化，与单轮相同。

{% include anim.html name="agentic-rollout-multi-turn-tools-sandboxes-and-environment-services-tool-agent-loop-steps" title="ToolAgentLoop 的状态机与 prompt_ids、response_mask、response_logprobs 一起增长的逐步演示（缩小为 prompt 4 个 token、两轮生成 3 + 2 个、工具输出 1 + 3 个）" %}

### 2. token 连续性

**环境返回的是文本，模型消费的是 token**，这一点不显眼但反复出问题。把工具输出用 chat template 包装成一条 `tool` 消息、再 tokenize 追加进上下文，与"模型在生成时看到的 token 序列"必须一致，否则 $$\log \pi_{old}$$ 对不上位置——训练时的 token 序列与采样时的不是同一个序列。三个具体的坑：

- **重新 tokenize 不幂等**：把已生成的 token 解码成文本、拼上工具输出、再整体 tokenize，边界处的 token 可能合并或拆分（`"...}\n"` 与 `"<|im_end|>"` 之间），得到与原来不同的 id 序列。正确做法是**只 tokenize 新增部分、直接拼接 id**，绝不整体重编。
- **chat template 的轮边界**：Qwen、GLM、MiniMax 各家的模板在 assistant 输出与 tool 消息之间插入的特殊 token 不同，模型生成到 `<|im_end|>` 就停，模板在它后面的换行不会被生成，增量拼接时要补回；模板写错一个换行，训练分布就带上一个系统偏移。verl 的 **Continuous Token** 就是把这层做成可复用的 builder，内置的 agent loop 只走这条路径：`create_continuous_token_builder` 按 `config.json` 的 `model_type` 选 builder（Qwen 的 `QwenContinuousTokenBuilder` 看到序列停在 `<|im_end|>` 就补一个换行），认不出的 `model_type` 退回通用 builder，不补任何边界 token。退错了训练不会报错，所以每个 worker 在第一次 rollout 之前先用几段固定对话对照 chat template 检查一遍，轮边界对不上就抛错（`rollout.multi_turn.tokenization_sanity_check_mode`，默认 `strict`）。
- **思考内容的处理**：推理模型的 `<think>` 段在多轮里是保留在上下文还是丢弃（Qwen3 的模板默认只保留最后一轮的思考），决定了上下文长度与训练时看到的序列——要与采样时一致。

这些问题在单轮 RL 里不存在（一次生成、无需拼接），在 Agent RL 里是[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)"训推不一致"的另一个来源：不是数值上的不一致，是**序列本身不一致**。

### 3. 每条轨迹一个协程

verl 的实现形状（`docs/advance/agent_loop.rst`）：`AgentLoopManager` 把一个 batch 的 prompt 切成块发给若干 `AgentLoopWorker`（Ray actor，CPU 进程）；每个 worker 为每条轨迹起一个 `AgentLoopBase.run()` **协程**，协程里 `await llm_client.generate(...)`、`await tool.execute(...)`，几千条轨迹是几千个协程在几十个 worker 进程上并发。用户只实现 `run()`——"给一个 prompt，怎样跑到底"——工具、环境、反思、多 agent 全是它内部的事；框架负责 LLM 服务的负载均衡与样本的收集。

这个结构决定了 agent loop worker 是 CPU 侧的**协调者**而不是执行者：它不跑测试，它调沙箱服务；它不做推理，它调 LLM 服务。它的瓶颈是协程数与 Python 的异步调度——几千条轨迹、每条每轮几次 await，单个 worker 进程扛几百条是常见上限，所以 `num_workers` 要按并发轨迹数配。

## 三、推理引擎侧

### 1. 前缀缓存：从二次到线性

第 $$i$$ 轮的上下文 = 前 $$i - 1$$ 轮的全部 + 本轮新增。没有前缀缓存，每轮 prefill 整个上下文：一条轨迹的总 prefill token 是 $$\sum_i C_i \approx$$ 轮数 × 平均上下文 = $$20 \times 20\text{K} = 400\text{K}$$；有前缀缓存（前 $$i - 1$$ 轮的 KV 还在），只 prefill 新增：总量 = 最终上下文 $$40\text{K}$$。**十倍**。

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)说过单轮 RL 里前缀缓存"省显存不省 FLOP"，Agent RL 里它是 FLOP 的决定因素：4000 条轨迹 × 400K = 1.6B token 的 prefill = 26 EFLOP（8B），32 卡 MFU 0.5 下 1600 秒；线性时 160 秒。

### 2. KV 驻留：缓存能命中多少

前缀缓存命中的前提是**KV 块还在显存里**。一条轨迹平均 20K 的上下文是 2.6 GB KV（8B、128 KiB/token），约 1800 条在飞要 4.7 TB；32 张卡的 KV 池按每卡 50 GB 是 1.6 TB，**只够 600 条**。而每条轨迹在两轮之间有 30 秒在等环境，这 30 秒里它的 KV 块占着显存不产生任何 token——vLLM 的前缀缓存按 LRU（least recently used，最久没用的先逐出）管理，等待期间新请求进来就把它逐出了。

粗估命中率：一张卡的 KV 池 50 GB，同一时刻挂在它上面的轨迹 56 条（1800 / 32），每条 2.6 GB，要全部驻留需要 147 GB——**三倍于池子**。命中率却不是三分之一。56 条轨迹轮流来访问，LRU 总是先逐出最久没用的那条，而它往往正是下一个要回来的，所以总量超过池子以后，命中率很快掉到接近零。也就是说**默认配置下 Agent RL 的 prefill 接近"没有前缀缓存"的账**，约 1.6B token、1600 秒。

| 做法 | 效果 | 代价 |
|---|---|---|
| 减少每张卡的在飞轨迹（多给 rollout 卡） | 每卡的轨迹降到池子放得下（本例约 19 条）时，命中率才明显上升 | GPU 更多，decode 并发更低 |
| KV 卸载到 CPU / 外部存储（vLLM 的 CPU offload、LMCache、Mooncake store connector） | 等待期间 KV 搬到主机内存，下一轮搬回 | 每轮 2.6 GB 的 PCIe 往返（单程 0.1 s，相对 30 s 的等待可忽略）；4.7 TB / 4 台机 = 每台约 1.2 TB 主机内存 |
| 更短的上下文（截断工具输出、摘要历史） | 上下文 40K → 15K，KV 与 prefill 都降 | 改变任务；训练目标里要包含「学会精简」 |
| 接受重 prefill，多给 prefill 算力 | — | prefill 是 compute-bound、MFU 高；1600 s 的 prefill 在 64 卡上 800 s |

Table: 改善 KV 驻留的四个方向与代价

第二条是推理服务侧的主流做法（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)讨论过 KV 的分层存储），verl 的 `reset_prefix_cache(reset_connector=True)` 里的 `connector` 就是为外挂 KV 存储留的口——权重换了，外挂存储里的 KV 也要清。

### 3. 粘性路由

前缀缓存只在**同一个推理实例**上有效——KV 在那张卡的显存里。所以一条轨迹的所有轮次必须路由到同一个实例：verl 的 `LLMServerClient` 第一轮选最空的实例、之后各轮**粘到**同一个实例（sticky session）。实例内部用了 data parallel 时，每个 DP rank 各有一份 KV，同一条轨迹还要固定在同一个 rank 上——verl v0.10.0 的发布说明给的数字是 SWE-bench Pro 上前缀缓存命中率从 0.81 升到 0.86、长会话快 10–15%。这组命中率比上一节的估计高得多：命中率主要看每张卡上挂多少条轨迹，不能直接搬到本例。粘性有三个后果：

- 负载不均：实例的负载由"落在它上面的轨迹在哪一阶段"决定，等环境的轨迹不占算力但占 KV；实例间的并发差异可达几倍。
- 与部分 rollout 的冲突：权重同步时 abort 后重提，若路由到别的实例，前缀缓存全丢；verl 的 `separate_async` 打开 `hybrid_rollout.enable_switch` 后，训练卡上的实例加入生成时会清掉粘性表（`clear_sticky_cache`）、让后面的请求重新分配——那是主动放弃缓存换负载均衡。
- 实例故障：一个实例挂了，它上面几百条轨迹的缓存全丢，重提到别处全部重 prefill——异构弹性 rollout（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)里 NIXL 那条路）的代价之一。

### 4. 低并发的 decode

同一时刻只有约四分之一的轨迹在生成（10 秒生成 / 40 秒一轮），每卡 56 条里有 14 条。回到[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的 decode 模型：每步读 16 GB 权重 + 14 × 20K × 128 KiB ≈ 37 GB 的 KV，共 53 GB / 2 TB/s ≈ 26 毫秒，出 14 个 token → **每卡 530 token/s**，是单轮 RL（2600）的五分之一。一轮 400 个 token 约 10.5 秒，和前面假设的 10 秒对得上。32M 个 token 要 32M / (32 × 530) ≈ 1880 秒。KV 读取占了每步的 70%——长上下文让 Agent RL 的 decode 是"KV 带宽受限"而不是"权重带宽受限"。MLA 或 KV 量化在这里的收益比单轮 RL 大得多。

### 5. 接口形态

推理引擎以**服务**形态存在（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)的 server 模式），两种接口：

- **token in / token out**（`generate(prompt_ids, sampling_params)`）：agent loop 自己维护 token 序列，拼接、mask、logprob 全在 loop 侧，训练所需的一切都精确——verl 内置的 tool agent loop 走这条路。
- **OpenAI 兼容的 chat completion**：接受 messages、返回文本。它的意义是**接入现成的 agent 框架**——Claude Code、mini-SWE-agent、OpenHands 一类 harness 只会说 OpenAI / Anthropic 的协议，不会给你 token id。代价是 token 连续性（第二章第 2 节）要由服务侧重建：网关记录每次请求实际用的 token 序列与 logprob，事后拼成训练样本。verl 的 uni-agent gateway 做的正是这层。

## 四、沙箱集群

### 1. 一次执行的成本

代码任务的一次工具调用是"在某个容器里跑一条命令"：

| 环节 | 时间 | 说明 |
|---|---|---|
| 容器启动（冷） | 1–5 s | 拉镜像、创建 namespace、挂载 |
| 容器启动（热池） | 50–300 ms | 预先起好、任务到了分配；Firecracker / gVisor 的 microVM 更慢一些 |
| 命令执行 | 0.1 s（cat 一个文件）– 几分钟（跑全部测试） | 方差的来源 |
| 输出收集与截断 | ms | 测试输出几 MB 要截到几 K token |
| 状态保持 | 整条轨迹（20 轮 × 40 s = 800 s） | 有状态：文件系统改动要跨轮保留 |
| 回收 | 100 ms – 1 s | 销毁 namespace、释放存储 |

Table: 一次工具调用（在容器里跑一条命令）各环节的时间

**状态**是沙箱与"无状态函数"的根本差别：轮 2 改了文件、轮 3 跑测试要看到改动，所以一条轨迹的沙箱从第一轮到最后一轮都要活着——等环境的 30 秒里沙箱在跑，等模型生成的 10 秒里沙箱在闲。要释放它得做快照（文件系统层的 overlay 提交 + 进程状态，几百毫秒到几秒），下一轮恢复。第一章那 1800 对 1300 的差就是"整条占着"与"两轮之间释放"的差。

### 2. 隔离与安全

RL 训练里跑的是**模型自己写的代码**，且训练目标是让它拿到高 reward——模型会找到任何能让测试通过的路径，包括改测试文件、mock 掉断言、读环境变量里的答案、访问网络查现成解。沙箱的隔离要求因此高于普通 CI：

- 文件系统：测试文件只读、或 reward 计算用一份模型碰不到的副本；
- 网络：默认断网，需要的依赖预装进镜像；
- 资源：cgroup 限 CPU / 内存 / 进程数（fork 炸弹是常见的"意外"）、超时强杀；
- 内核：容器共享宿主内核，gVisor / Firecracker / Kata 一类用户态内核或 microVM 把它隔开——多 5–20% 的执行开销与更长的启动。

reward hacking 在算法侧是奖励设计问题，在系统侧是**沙箱的边界就是 reward 的边界**：沙箱能被绕过的地方，就是 reward 会被刷的地方。

### 3. 并发与配比

1800 个并发沙箱、每个 2 vCPU + 4 GB，是 3600 核、7 TB 内存——约 45 台 80 核机器。与 4 台 8 卡 GPU 机器（32 卡 rollout）并列，**CPU 机器数是 GPU 机器数的十倍**。按价格（H100 机器约为 80 核 CPU 机器的 10–15 倍），两边同量级。这个比例随任务变：

| 任务类型 | 每轮环境耗时 | 每轨迹轮数 | 环境 : 模型（墙钟） | 沙箱 : GPU（并发比） |
|---|---|---|---|---|
| 数学（规则验证） | ms | 1 | ≈ 0 | 不需要沙箱 |
| 简单工具（搜索、计算器） | 0.1–1 s | 3–5 | 1 : 5 | 每卡几十个轻量进程 |
| 代码（单元测试） | 10–60 s | 15–30 | 3 : 1 | 每卡 50–60 个容器 |
| SWE-bench 类（完整测试套件） | 1–10 min | 20–50 | 10 : 1 | 每卡 100+ 个容器，单条轨迹小时级 |
| 浏览器 / GUI | 1–5 s（渲染） | 20–100 | 2 : 1 | 每个环境 1–2 GB 内存（浏览器） |

Table: 各类任务的环境耗时、轮数与环境 : 模型配比

沙箱并发数成了**第三个配比变量**：rollout 卡数、训练卡数、沙箱数三者要让"生成、环境、训练"三段的吞吐匹配。沙箱不够，GPU 上的轨迹卡在"等沙箱分配"；沙箱太多，CPU 集群空转。它比 GPU 配比好调——CPU 机器可以按分钟弹性伸缩，Kubernetes 的 HPA 按排队深度扩容是现成的。

### 4. 镜像与冷启动

每个任务（SWE-bench 的每个 issue）有自己的仓库、依赖、Python 版本——**镜像是按任务的**，几千个任务几千个镜像、每个几 GB。每步 rollout 要在几十台机器上各起几十个容器，镜像分发是启动时间的大头：预热（把本步会用到的镜像提前拉到节点）、分层共享（基础层复用）、镜像仓库的带宽（几十台机器同时拉 5 GB 是几百 GB 的流量）。热池只能对"通用镜像"预起，任务专属的镜像只能预拉。SWE-bench 规模的训练里，**镜像管理是沙箱平台的主要工程量**，不是容器运行时。

> [!NOTE] Java 经验参照：会话黏性，而且是两重的
>
> 一条轨迹的后续轮次必须回到同一个容器，因为上一轮改过的文件在那里——这就是把请求按 session 粘到同一台应用服务器。不成立的地方有两处。一是状态能不能外置：Java 里把会话放进 Redis 就能让服务器变无状态，粘性只是优化；这里的「状态」是一个跑了十九轮的工作目录（改过的代码、装过的依赖、起着的进程），没法序列化进共享存储，所以粘性是硬要求，丢了这条轨迹就废了。二是粘性有两重：轨迹既要粘在同一个沙箱上（为了文件），也要粘在同一个推理实例上（为了 KV 前缀缓存），而这两件事的调度目标并不一致——沙箱按 CPU 负载分，推理实例按 KV 命中率分。这是 Agent RL 的调度比普通在线服务难的根本原因。

## 五、环境与 reward 的服务化

### 1. 为什么是服务

agent loop 需要环境，训练器需要 reward，推理引擎需要都不知道。把环境（沙箱）与 reward 做成独立服务、agent loop 通过 HTTP / gRPC 调用，三个理由：

- **独立扩缩与故障域**：沙箱集群挂一台机器不影响 GPU 任务；GPU 任务重启不用重建沙箱池。
- **复用**：同一个环境服务给 RL 训练、评测、SFT 数据生成用；沙箱平台是公司级基础设施，不是某个训练任务的一部分。
- **接现成的 agent**：服务化的另一面是**模型也是服务**——推理引擎以 OpenAI / Anthropic 兼容接口暴露，任何现成的 harness 都能连上来。

### 2. 黑盒 agent 与网关

verl 的子项目 **uni-agent** 是这样做的：

1. 一个网关（Uni-Agent Gateway）站在推理引擎前面，对外是 OpenAI / Anthropic 兼容的 endpoint；
2. Claude Code、mini-SWE-agent 或任何说这两种协议的 harness 直接把它当模型用，不用为 RL 改一行；
3. 网关记录每个会话里每次请求的 token 序列、采样的 logprob、版本号，会话结束后拼成一条训练轨迹进样本缓冲。

verl v0.9.0 发布说明给的数字是 **1000+ 个并发有状态会话**。

它解决的是"训练用的 agent 与部署用的 agent 是同一个"——训练时的 prompt 组织、工具定义、重试逻辑与线上一致，训练分布不漂移。代价在网关：

- token 连续性由网关重建（第二章第 2 节的全部问题），且 harness 可能在轮与轮之间**改写**历史（压缩上下文、删旧消息），网关看到的是一串不连续的请求，要决定哪些能拼成一条轨迹；
- reward 在 harness 之外算（测试结果），要与会话对上；
- harness 的行为（重试、并行工具调用、子 agent）让"一条轨迹"的定义变模糊——子 agent 的调用是同一条轨迹的分支还是另一条样本？

slime 的 `slime/agent` 模块、AReaL 的 `RolloutWorkflow`（`arun_episode`）是同一方向的不同形态：前者把 agent 逻辑作为 rollout 函数（`--custom-generate-function-path`）插进 Data Buffer 通路，自带 OpenAI / Anthropic 两种协议的适配器和一个最小的 `Sandbox` 接口（执行命令、读写文件）；后者把它作为工作流类。三者共同的结论是：**agent 逻辑不属于训练框架**，框架只提供"给一条轨迹"的接口。

### 3. 三种 reward，一条通路

| 形态 | 在哪算 | 时间 | 方差 | 与 rollout 的关系 |
|---|---|---|---|---|
| 规则验证器 | CPU 进程（agent loop worker 或 reward worker） | ms | 小 | 轨迹结束立刻算 |
| 代码执行 / 环境状态 | 沙箱 | s – min | 大 | 就是最后一轮的环境调用；或在轨迹结束后再跑一次隐藏测试 |
| 生成式 RM / 评判模型 | 另一个 LLM 推理服务 | s | 中 | 需要 GPU：独立池或与 rollout 共置；本身是一个 serving 作业 |

Table: 三种 reward，一条通路

verl 的 **Reward Loop**（`RewardLoopManager` + 若干 `RewardLoopWorker`）把三种做成同一个接口：轨迹完成 → 分块发给 reward worker 并行算 → 结果写回样本。生成式 RM 的推理实例由 `reward.reward_model.enable_resource_pool` 决定是独立池还是共置——`separate_async` 模式**要求独立池**，因为 standalone rollout 实例从不暂停、没有空闲显存给 RM 用（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)提到的 `PPOTrainerSeparateAsync.__init__` 里的断言）。

生成式 RM 是第四个 GPU 负载：它也是 decode（评判要生成理由）或 prefill（打分只要一次前向），也有自己的权重（可能是另一个模型，不需要同步；也可能就是策略自己——self-reward，那就要同步）。规模上它常与 rollout 同量级（每条轨迹评一次、输入是整条轨迹 40K token），在 GPU 配比里要单独算一列。

## 六、长尾与调度

### 1. 环境方差

单轮 RL 的长尾来自回答长度（$$L_{max} / \bar L = 4$$–10）；Agent RL 的长尾来自环境：

| 来源 | 典型 | 极端 |
|---|---|---|
| 单次测试的执行时间 | 30 s | 超时 10 min（死循环、等网络） |
| 轮数 | 20 | 到上限 50（模型反复试错） |
| 沙箱排队 | 0 | 几分钟（并发不够、镜像冷） |
| 重试 | 0 | 3 次（沙箱崩、网络抖） |
| 一条轨迹 | 800 s | 1–2 小时 |

Table: 环境方差

$$f$$（长尾占比）在这里轻易到 0.8 以上：一步里 95% 的轨迹 15 分钟完成，最后 5% 卡在超时与重试上再花 30 分钟。**同步形态下 GPU 在这 30 分钟里几乎全空**。[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)那张表的最后两行——异步 / 共置 2.5 到 4.9 倍——就是这个场景。

### 2. 轨迹级的超时、重试与丢弃

| 层级 | 机制 | 落点 |
|---|---|---|
| 单次工具调用 | 超时（如 120 s）→ 返回 "timeout" 给模型，轨迹继续 | 沙箱服务 |
| 单轮生成 | max_tokens；生成被 abort（权重同步）→ 续接 | 推理引擎 / agent loop |
| 轨迹 | 最大轮数；总时长上限 → 强制结束、按当前状态算 reward | agent loop |
| 组 | G 条里有失败 → failure 组 → 淘汰 / padding / 补发（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)） | replay buffer |
| 步 | 缓冲里终态组够了就训练，不等剩下的 | trainer |

Table: 轨迹级的超时、重试与丢弃

每一层的选择都是分布上的取舍：

1. 超时返回给模型，让它"学会处理超时"——但训练数据里从此多了超时样本；
2. 强制结束的轨迹 reward 通常是 0，会让模型学到"别做太多轮"——可能是好事，也可能不是；
3. failure 组丢弃，偏向"不出错的任务"。

[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的诊断表在这里要加一列：**各层超时 / 重试 / 丢弃的计数与它们的任务分布**。

### 3. 部分 rollout：沙箱执行中不能中断

[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)的部分 rollout 在这里受限：权重同步要 abort 在飞请求，但一条 Agent 轨迹的"在飞"可能是**沙箱正在跑测试**——推理引擎侧没有请求可 abort。能切的地方有两处："一轮生成的中间"（abort 生成、保存 token、续接——与单轮相同，verl 的 `FullyAsyncLLMServerClient.generate` 在一次生成内部就这样做，agent loop 感觉不到）和"轮与轮之间"（等本轮工具返回、下一轮用新权重）；沙箱执行本身不能中断续接（状态在容器里）。所以 Agent RL 里一条轨迹跨的版本数 ≈ 轨迹墙钟 / 同步间隔 = 800 / 150 ≈ 5，比单轮 RL 大，staleness 的上限要放宽、decoupled loss 更接近必需。

### 4. 调度的两个目标

agent loop 的调度器同时要满足：**沙箱利用率**（不让容器闲着等模型）与 **GPU 利用率**（不让推理引擎闲着等环境）。两者的自然节律相反（一条轨迹在两侧交替），靠**多路并发**填平——在飞轨迹数是沙箱数的 1.3 倍左右（一条在生成时另 0.3 条在等）、是 GPU 并发能力的 4 倍左右。这个比例随任务的"环境 : 模型"墙钟比（第四章第 3 节的表）变，也随训练变（模型变强、轮数变少、测试更快通过）。

## 七、环境账与 GPU 账

### 1. 把环境加进账本

[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的三本账加一本：

| 账 | 项 | 公式 | 本例 / 说明 |
|---|---|---|---|
| 环境账（一步） | 执行次数 | N_exec = B · G · 轮数 | |
| ^^ | CPU 时间 | Σ 执行时间 × 每次核数 | 8 万次 × 30 s × 2 核 = 1300 CPU·h |
| ^^ | 沙箱·秒 | 有状态：B · G · 轨迹墙钟<br/>可释放：Σ 执行时间 | 3.2 M / 2.4 M 沙箱·s |
| ^^ | 所需并发 | 沙箱·秒 / 目标墙钟 | 1800 / 1300 |
| ^^ | 镜像流量 | 节点数 × 本步任务镜像的总大小 | |
| GPU 账的变化 | decode | B · G · 轮数 · 每轮生成 token | 与单轮同公式，但并发低、KV 长 → 每卡 token/s 降到五分之一左右 |
| ^^ | prefill | 线性（全命中）到二次（全重算） | 由 KV 驻留决定；常接近二次 |
| ^^ | 训练 token | B · G · 最终上下文 | 八成 mask = 0 |
| ^^ | 生成式 RM | + B · G · 最终上下文 的一次前向或一次生成 | |

Table: 环境账与 GPU 账的变化

### 2. 核心问题的数字

| 项 | 值 | 说明 |
|---|---|---|
| 容器执行 | 80,000 次 | |
| CPU·小时 | 667 / 1300 | 每次执行 1 核 / 2 核 |
| 并发沙箱（30 分钟） | 1800 / 1300 | 有状态 / 可释放 |
| GPU（32 卡）在 30 分钟里 | decode ~1880 s<br/>prefill 160–1600 s<br/>合计 2040–3480 s，做不完 | prefill 视 KV 驻留，默认接近 1600<br/>30 分钟完成要 36–62 张卡<br/>同步形态收尾时还要空等最慢的环境，异步形态下 rollout 卡持续有活 |
| 训练侧 | 12.8 EFLOP（8B），约 1010 s | 160 M token 的前向 + 反向（6N）+ 参考（2N）+ 旧策略（2N）= 10N × 160 M<br/>32 卡 MFU 0.4 |

Table: 核心问题的数字

**这一步训练侧的 FLOP（12.8 EFLOP）是单轮 8B 推理场景同口径（10N，5.7 EFLOP）的两倍多**——因为要过 160M 个 token 的前向 + 反向，虽然只有两成有梯度。Agent RL 不是"生成占 90%"，是"三段都重、外加一个 CPU 集群"。

### 3. 配比

三个池（rollout GPU、训练 GPU、沙箱 CPU）的配比原则仍是"三段吞吐相等"：

$$\frac{\text{rollout 卡数}}{\text{训练卡数}} = \frac{T_{gen+prefill}}{T_{train}}, \qquad \text{沙箱数} = \frac{B \cdot G \cdot \text{轨迹墙钟}}{\text{目标步时间}}$$

前者按上面的账是 2040–3480 s 对 1010 s，即 2 : 1 到 3.4 : 1，命中率越低越要往 rollout 侧挪；后者是新增的、且最容易随训练漂移（轮数与测试时长都在变）。

## 八、verl 的实现

### 1. 落点

| 组件 | 路径 | 说明 |
|---|---|---|
| AgentLoopBase / run() | verl/experimental/agent_loop/agent_loop.py | 用户实现；返回 AgentLoopOutput(prompt_ids, response_ids, response_mask, …) |
| 内置 loop | single_turn_agent_loop.py · tool_agent_loop.py | 单轮；多轮工具调用（tool_parser 解析 `<tool_call>`） |
| AgentLoopManager / Worker | agent_loop.py；v1：trainer/ppo/v1/agent_loop_tq.py | manager 切 batch、worker 起协程；v1 版把输出直接写 TransferQueue |
| LLMServerClient | workers/rollout/llm_server.py · router.py | 首轮最空实例、之后粘性（router.py 的 GlobalRequestLoadBalancer）；FullyAsyncLLMServerClient 带重试（abort 后重提） |
| vLLMHttpServer / SGLangHttpServer | vllm_rollout/vllm_async_server.py · sglang_rollout/async_sglang_server.py | generate（token in/out，Ray 调用）与引擎自带的 OpenAI 兼容 HTTP 接口 |
| Continuous Token | utils/tokenizer/continuous_token_wiring.py | 轮边界的 token 连续性 builder，按模型家族选；内置 loop 唯一的拼接路径 |
| RewardLoopManager / RewardLoopWorker | experimental/reward_loop/ · docs/advance/reward_loop.rst | 规则 / 沙箱 / 生成式 RM 同一接口<br/>num_workers 并行<br/>RM 独立池或共置 |
| uni-agent | 独立仓库 verl-project/uni-agent | 网关 + 会话记录 + 轨迹重建；1000+ 并发会话 |
| 工具定义（有状态） | rollout.multi_turn.tool_config_path | YAML 里写 OpenAI function schema；工具实现继承 BaseTool（create / execute / calc_reward / release） |
| 工具定义（无状态） | rollout.multi_turn.function_tool_path | 一个 Python 文件，函数加 `@function_tool`，schema 从类型注解和 docstring 推出；没有 create / release |

Table: Agent rollout 各组件在 verl 源码中的落点

`BaseTool` 的四个方法：`create`（建实例，接口注释写的是「为一条轨迹」）、`execute`（一次调用）、`calc_reward`（工具侧的 reward，如测试通过数）、`release`（回收实例）。内置的 `ToolAgentLoop` 在每次工具调用里依次调 `create` → `execute` → `release`，实例只活一次调用，也不调 `calc_reward`（`execute` 返回的单步 reward 记进 `tool_rewards`）。所以要跨轮保留沙箱，工具实现得自己按轨迹找回同一个沙箱（`execute` 拿得到整个 `agent_data`，会话数据可以放进它的 `extra_fields`），或者自己写一个 agent loop。两个默认值在代码任务里通常要改：工具输出超过 `max_tool_response_length`（默认 256 个字符）会被截断，一轮里最多执行 `max_parallel_calls`（默认 1）个调用。

### 2. 一条轨迹在 v1 里的路

```mermaid
%% 图：一条轨迹在 verl v1 里的路：中间的循环是 Agent 特有的部分
flowchart TB
    T["driver：trainer._add_batch_to_generate"] --> M["driver：AgentLoopManagerTQ 取 prompt"] --> G
    subgraph W["AgentLoopWorkerTQ（CPU 侧 Ray actor）：每条轨迹一个 AgentLoopBase.run() 协程"]
        direction TB
        G["轮 i：llm_client.generate(prompt_ids)"]
        P["tool_parser 解析"]
        A["追加 token：continuous token builder 只编码新增的 tool 消息，补上轮边界后拼接"]
        R["<b>结束：AgentLoopOutput</b><br/>• 逐 token 的 response_mask、logprob<br/>• extra_fields：min / max_global_steps、tool_rewards<br/>• reward loop 打分"]
        Q["写 TransferQueue：key {uid}_{session}_{index}，tag status=success"]
    end
    S["GPU 侧推理实例：vLLMHttpServer → vLLM engine（前缀缓存命中与否）"]
    X["沙箱 / 工具服务（CPU 集群）：tool.execute 经 HTTP 调用"]
    G -->|粘性| S
    S --> P
    P -->|有工具调用| X
    X --> A
    A -->|下一轮| G
    P -->|无工具调用 / 到轮数上限| R
    R --> Q
    Q --> F["组内 G 条都结束：组 uid 的 tag 置 status=finished"] --> B["driver：ReplayBuffer 看到组终态"] --> TR["driver：trainer 取 batch → 训练"]
```

与单轮 RL 唯一不同的是图中间那个循环——推理引擎、缓冲、训练器都不知道这是 Agent 轨迹。这是 agent loop 抽象的价值：**Agent RL 对基础设施的新要求全部落在 rollout 一侧**，形态（[《系统形态》](/rl-system-topologies-colocate-disaggregate-async.html)）、显存（[《共置》](/colocated-trainer-and-rollout-engine-memory-handoff.html)）、同步（[《权重同步》](/weight-sync-from-training-shards-to-inference-shards.html)）、异步（[《异步与 off-policy》](/async-rl-staleness-partial-rollout-and-off-policy-correction.html)）的机制原样适用。

### 3. 多模态

VLM（vision-language model，视觉语言模型） 的 Agent（GUI 操作、网页浏览）在这条路上多两样：环境返回的是**图像**（截图），进上下文前要过 vision encoder（推理引擎的 `reset_mm_cache` / `reset_encoder_cache` 在权重同步后也要清）；图像 token 多（一张截图几百到上千 token），上下文涨得更快、KV 驻留更差。系统形态不变，账更重。

## 九、本文小结

### 1. 要点回顾

- Agent RL 的 rollout 是一个分布式系统：推理服务 + agent loop 协程 + 工具网关 + 沙箱集群 + reward 服务 + 样本缓冲；一条样本是几十轮、几万 token 的轨迹，八成 token 来自环境（`response_mask = 0`，不进 loss 但过前向 + 反向）。
- **token 连续性**是 Agent RL 特有的训推不一致：只拼接新增 token、不整体重编，chat template 的轮边界按模型家族处理（verl 的 Continuous Token）。
- 推理引擎侧：前缀缓存把 prefill 从二次降到线性（十倍），但**KV 驻留**决定命中率——在飞轨迹的 KV 约是 KV 池的三倍，等环境的几十秒里被逐出，默认配置下 prefill 接近"没有缓存"的账；KV 卸载到主机内存 / 外部存储是主要出路；粘性路由是前提也是负载不均的来源；低并发 + 长上下文让 decode 变成 KV 带宽受限，每卡 token/s 降到单轮 RL 的五分之一。
- 沙箱集群：有状态（整条轨迹占着）、隔离要求高于 CI（模型会刷 reward，沙箱边界就是 reward 边界）、镜像按任务（分发是主要工程量）；**沙箱并发数是第三个配比变量**，CPU 机器数常是 GPU 机器数的十倍、成本同量级。
- 服务化：环境与 reward 做成服务，模型也做成服务（OpenAI / Anthropic 兼容），于是现成的 harness（Claude Code、mini-SWE-agent）能直接接进训练——uni-agent 的网关记录会话、重建轨迹，1000+ 并发；三种 reward（规则 / 沙箱 / 生成式 RM）走同一个 Reward Loop，生成式 RM 是第四个 GPU 负载、`separate_async` 下必须独立池。
- 长尾来自环境方差（超时、轮数、排队、重试），$$f > 0.8$$，同步形态不可用；超时 / 重试 / 丢弃每一层都是分布上的取舍；部分 rollout 能切在生成中或两轮之间，沙箱执行不可中断，所以轨迹跨的版本数更多、decoupled loss 接近必需。
- 核心问题的数字：8 万次执行、667–1300 CPU·h、1300–1800 并发沙箱；GPU 侧 decode 约 1880 秒、prefill 160–1600 秒（默认接近上限），32 张卡在 30 分钟里做不完，要 36–62 张；训练侧 12.8 EFLOP——**三段都重，外加一个 CPU 集群**。

### 2. 速查表

- **环境账**：执行次数 B·G·轮数 · CPU·h = Σ 执行时间 × 核数 · 沙箱并发 = 沙箱·秒 / 目标墙钟（有状态：B·G·轨迹墙钟）
- **prefill**：全命中：B·G·最终上下文 · 全重算：B·G·轮数·平均上下文（≈ 10×）· 实际由 KV 驻留决定
- **KV 驻留**：需要 = 在飞轨迹 × 平均上下文 × k_kv；池子 = 卡数 × KV 池；LRU 下比值超过 1 后命中率很快接近零
- **decode**：并发 = 在飞轨迹 × (生成时间 / 一轮时间)；每步读 权重 + 并发 × 上下文 × k_kv → 长上下文下 KV 主导
- **配比**：rollout : train ≈ T_gen+prefill : T_train（本例 2 : 1 到 3.4 : 1）· 沙箱数独立配 · 生成式 RM 单独一列
- **长尾**：f = 环境长尾 / 总 → 0.8+；部分 rollout 边界 = 生成中 / 轮间；轨迹跨版本 ≈ 轨迹墙钟 / T_int（同步间隔）
- **接口**：token in/out（精确）· OpenAI/Anthropic 兼容（接现成 harness，网关重建轨迹）
- **verl**：AgentLoopBase.run · AgentLoopManagerTQ · LLMServerClient（粘性）· BaseTool(create/execute/calc_reward/release) · RewardLoop · uni-agent

### 3. 下一篇

前面各篇把机制讲完了：结构与编程模型、样本通路、权重同步、账、形态、显存换手、异步、环境。每一个机制在 verl 里都有实现，但到现在为止只是"落点"——一个文件名、一个函数名。《verl 源码导读》从 `main_ppo` 的入口开始，按"一个配置文件怎样变成一组 Ray worker、一步训练怎样在它们之间流动"的顺序把这些落点串成一条线：单控制器、worker 组与分发装饰器、资源池与共置、rollout server、checkpoint engine、replay buffer、agent loop；末尾用一节看 slime（少一层抽象）与 AReaL（异步优先）在这条线的哪几段做了不同的选择：

> **一步在 verl 里走一整圈：一条样本从推理引擎进训练器，一个参数从优化器更新完成到推理引擎用它生成下一个 token，各经过哪些函数、哪些进程、哪条链路？slime 和 AReaL 在这一圈的哪一段做了不同的选择？**

《verl 源码导读》——从一个 GRPO 配置追到每个 worker。

**实践建议**：不需要 SWE-bench 规模。用 verl 的 `tool_agent_loop` 接一个最小的沙箱工具（一个容器池 + 一个 `execute` 跑 `python -c`），在 8 卡上用小模型跑几十步的多轮 RL；记三条曲线：每步的环境时间分布（各轨迹的墙钟直方图）、推理引擎的前缀缓存命中率（先把 `rollout.disable_log_stats` 设成 `False`，再看 vLLM 日志里周期打印的 prefix cache hit rate，或 Prometheus 的 `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`）、GPU 的空闲比例（nvidia-smi 的采样）。然后把在飞轨迹数翻倍，看命中率掉多少、prefill 时间涨多少——那就是本篇第三章第 2 节的账在你的配置下的样子。

## 十、自测

1. 500 任务 × $$G = 8$$ × 20 轮、每次执行 30 秒 × 4 核：多少次执行、多少 CPU·小时？30 分钟内完成要多少并发沙箱（无状态与有状态各算）？

   <details markdown="1"><summary>答案</summary>

   8 万次执行；$$80000 \times 30 \times 4 / 3600 \approx 2667$$ 核·小时（文中按 1–2 核算是 667–1300）；无状态：$$80000 \times 30 / 1800 \approx 1333$$ 个；有状态（整条轨迹占一个）：$$4000 \times 800 / 1800 \approx 1800$$ 个。

   </details>

2. 一条 20 轮、最终 40K token 的轨迹，前缀缓存全命中与全重算的 prefill 各多少 token？实际由什么决定？

   <details markdown="1"><summary>答案</summary>

   全命中：只 prefill 每轮新增的部分，合计 ≈ 40K；全重算：每轮 prefill 全部历史 $$\sum$$ 平均上下文 ≈ 20 × 20K = 400K，10 倍；实际由 KV 驻留决定——在飞轨迹 × 平均上下文 × $$k_{kv}$$ 与 KV 池的比值超过 1 后，LRU 的命中率很快接近零，实际接近全重算。

   </details>

3. 为什么 Agent 训练里“低并发 + 长上下文”让 decode 每卡 token/s 降到单轮 RL 的五分之一？

   <details markdown="1"><summary>答案</summary>

   每步读的字节 = 权重 + 并发 × 上下文 × $$k_{kv}$$；平均上下文 20K 时 KV 项占七成，而同时在生成的只有在飞轨迹的四分之一（每卡 14 条，单轮 RL 是 92 条）——每步读 53 GB、26 毫秒，只出 14 个 token，每卡 530 token/s，单轮 RL 是 2600。

   </details>

4. “沙箱边界就是 reward 边界”是什么意思？对隔离提出了什么高于 CI 的要求？

   <details markdown="1"><summary>答案</summary>

   reward 来自沙箱里的测试结果，模型能碰到的一切都可能被用来刷分——改测试文件、读隐藏答案、伪造输出；所以隐藏测试只读且不可见、网络隔离、文件系统与进程隔离、执行结果由沙箱外的判定器读取，任何一处漏就是 reward hacking 的入口。

   </details>

5. 为什么 Agent RL 里同步形态几乎不可用、decoupled loss 接近必需？

   <details markdown="1"><summary>答案</summary>

   长尾来自环境方差（超时、轮数、排队、重试），$$f > 0.8$$——同步形态下 GPU 大部分时间在等最慢的环境；异步后一条轨迹几十分钟、跨多个权重版本，部分 rollout 在沙箱执行时切不了，staleness 大且分段，三份 logprob 的 decoupled 修正才能保住训练信号。

   </details>

[^q0]: 执行次数 $$B \times G \times \text{轮数} = 500 \times 8 \times 20 = 8$$ **万次**容器执行；每次几十秒 × 核数，合计 **667–1300 CPU·小时**；要在 30 分钟内完成，沙箱并发 = 沙箱·秒 / 目标墙钟 ≈ **1300–1800 个**——而且沙箱是有状态的（整条轨迹占着一个），并发数由在飞轨迹数决定；CPU 机器数常是 GPU 机器数的十倍、成本同量级——沙箱并发是第三个配比变量。详见[第四章](#四沙箱集群)、[第七章](#七环境账与-gpu-账)。
[^q1]: 32 张卡一直在忙，而且做不完：约 1800 条轨迹同时在跑，每卡 14 条在生成、530 token/s，decode 就要约 1880 秒；再加 prefill 160–1600 秒，合计要 36–62 张卡才能压进 30 分钟。prefill 的范围这么大，是因为一条 40K 的轨迹每轮要 prefill 全部历史，前缀缓存能把它从二次降到线性，但 **KV 驻留**决定命中率——在飞轨迹的 KV 约是 KV 池的三倍，等环境的几十秒里被逐出，默认配置下 prefill 接近「没有缓存」的账，KV 卸载到主机内存 / 外部存储是主要出路。GPU 空等环境主要出现在同步形态的收尾：等最慢的那几条轨迹。训练侧 12.8 EFLOP——八成 token 是环境返回的（`response_mask = 0`，不进 loss 但过前向反向）。详见[第三章](#三推理引擎侧)、[第六章](#六长尾与调度)、[第七章](#七环境账与-gpu-账)。
