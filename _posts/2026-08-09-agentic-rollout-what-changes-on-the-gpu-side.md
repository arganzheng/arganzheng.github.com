---
layout: post
series: rl-post-training-infra
title: "RL 后训练基础设施（09）：Agentic rollout——多了环境，GPU 侧怎样变"
subtitle: "Agentic Rollout: What Changes on the GPU Side"
tags: [RL, verl, Agent, vLLM, Kubernetes, AI, AI-Infra]
catalog: true
updated: 2026-12-30
---

> **更新 @2026-12-29**：源码与配置换成 verl v0.10.0、vLLM v0.35.0。与旧版本差别最大的两处：多轮 token 拼接只剩 Continuous Token 一条路径（v0.9.0 里默认关闭），启动时还会对照 chat template 检查一遍；无状态的工具可以直接写成一个 Python 函数，不必继承 `BaseTool`。

前面各篇的 rollout 是一件事：推理引擎批量生成。Agent 训练里它变成了一个分布式系统：模型生成一段，解析出工具调用，某个容器里跑一次测试（几十秒），结果追加进上下文，再生成——重复二十轮；同一时刻几千条这样的轨迹在跑，每条占着一个有状态的沙箱；reward 不是一个规则函数，是"测试通过了几个"。500 个代码任务 × $$G = 8$$ × 20 轮是 **8 万次容器执行**，每次 30 秒就是 **670 个 CPU·小时**——与模型侧这一步的二三十个 GPU·小时按价格算是同一量级；要在 30 分钟内跑完，需要 **1300 到 1800 个并发沙箱**，取决于沙箱能否在两轮之间释放。

GPU 这一侧并不闲。同一时刻约 1800 条轨迹在跑，其中四分之一在生成，摊到 32 张卡每张只有 14 条，每条又带着几万 token 的上下文，每卡每秒只出 530 个 token：**光 decode 就要约 1880 秒，32 张卡在 30 分钟里做不完**。再加上 **prefill 可能和 decode 一样贵**——一条轨迹二十轮、上下文涨到 40K，如果每轮都把整个上下文重新 prefill，8B 模型这一步的 prefill 是 26 EFLOP、1600 秒；有完美的前缀缓存它是 160 秒。两者之间差十倍，决定因素是**几千条轨迹的 KV 有多少能在两轮之间留在显存里**——而按[《负载画像》](/rl-step-ledger-flops-bytes-seconds.html)的账，留不下多少。

> **GPU 这一侧在这 30 分钟里做了什么？[^q1]**

## 一、总览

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

{% include anim.html name="agentic-rollout-what-changes-on-the-gpu-side-tool-agent-loop-steps" title="ToolAgentLoop 的状态机与 prompt_ids、response_mask、response_logprobs 一起增长的逐步演示（缩小为 prompt 4 个 token、两轮生成 3 + 2 个、工具输出 1 + 3 个）" %}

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

## 四、环境账与 GPU 账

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

## 五、verl 的实现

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

## 六、本文小结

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

**实践建议**：不需要 SWE-bench 规模。用 verl 的 `tool_agent_loop` 接一个最小的沙箱工具（一个容器池 + 一个 `execute` 跑 `python -c`），在 8 卡上用小模型跑几十步的多轮 RL；记三条曲线：每步的环境时间分布（各轨迹的墙钟直方图）、推理引擎的前缀缓存命中率（先把 `rollout.disable_log_stats` 设成 `False`，再看 vLLM 日志里周期打印的 prefix cache hit rate，或 Prometheus 的 `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`）、GPU 的空闲比例（nvidia-smi 的采样）。然后把在飞轨迹数翻倍，看命中率掉多少、prefill 时间涨多少——那就是本篇第三章第 2 节的账在你的配置下的样子。

## 七、自测

1. 一条 20 轮、最终 40K token 的轨迹，前缀缓存全命中与全重算的 prefill 各多少 token？实际由什么决定？

   <details markdown="1"><summary>答案</summary>

   全命中：只 prefill 每轮新增的部分，合计 ≈ 40K；全重算：每轮 prefill 全部历史 $$\sum$$ 平均上下文 ≈ 20 × 20K = 400K，10 倍；实际由 KV 驻留决定——在飞轨迹 × 平均上下文 × $$k_{kv}$$ 与 KV 池的比值超过 1 后，LRU 的命中率很快接近零，实际接近全重算。

   </details>

2. 为什么 Agent 训练里“低并发 + 长上下文”让 decode 每卡 token/s 降到单轮 RL 的五分之一？

   <details markdown="1"><summary>答案</summary>

   每步读的字节 = 权重 + 并发 × 上下文 × $$k_{kv}$$；平均上下文 20K 时 KV 项占七成，而同时在生成的只有在飞轨迹的四分之一（每卡 14 条，单轮 RL 是 92 条）——每步读 53 GB、26 毫秒，只出 14 个 token，每卡 530 token/s，单轮 RL 是 2600。

   </details>

[^q1]: 32 张卡一直在忙，而且做不完：约 1800 条轨迹同时在跑，每卡 14 条在生成、530 token/s，decode 就要约 1880 秒；再加 prefill 160–1600 秒，合计要 36–62 张卡才能压进 30 分钟。prefill 的范围这么大，是因为一条 40K 的轨迹每轮要 prefill 全部历史，前缀缓存能把它从二次降到线性，但 **KV 驻留**决定命中率——在飞轨迹的 KV 约是 KV 池的三倍，等环境的几十秒里被逐出，默认配置下 prefill 接近「没有缓存」的账，KV 卸载到主机内存 / 外部存储是主要出路。GPU 空等环境主要出现在同步形态的收尾：等最慢的那几条轨迹。训练侧 12.8 EFLOP——八成 token 是环境返回的（`response_mask = 0`，不进 loss 但过前向反向）。
