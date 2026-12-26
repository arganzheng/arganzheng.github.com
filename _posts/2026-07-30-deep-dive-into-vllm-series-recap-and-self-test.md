---
layout: post
series: deep-dive-into-vllm
title: "大模型推理系统揭秘（19）：系列总结与通关自测"
subtitle: "Deep Dive into vLLM: Series Recap and Final Self-Test"
tags: [AI, AI-Infra, Inference]
catalog: true
date: 2026-07-30 20:00:00
updated: 2026-12-24
---

十八篇正文回答了一个问题：**一个文本生成请求，为什么会演化成一个涉及计算、显存、调度、通信与状态管理的复杂系统——vLLM 又是怎样把它组织起来的**。前三篇定义问题、立尺子、画全景（[《vLLM 整体架构》](/vllm-architecture-overview.html)用 4+1 视图讲清有哪些模块和进程、控制面与数据面怎样分开，函数级的调用栈落在[《Scheduler》](/scheduler-batch-and-fairness.html)、[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《从 token 到响应》](/tokens-to-response-output-parsing.html)）；[《从 messages 到 token》](/messages-to-tokens-chat-template.html)和《从 token 到响应》是一个请求的一头一尾，在 API Server 里做文本和 token 的互相转换；中间的《Scheduler》、[《KV Cache》](/kv-cache-memory-core.html)、《GPU 执行》是单机上的三个战场（调度、KV Cache、GPU 执行，《GPU 执行》先讲调度结果怎样被翻译成 GPU 张量，让 forward 轮数变少的投机解码也归在执行）；[《Multi-GPU》](/multi-gpu-scaling-strategies.html)、[《PD 分离》](/prefill-decode-disaggregation.html)、[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)沿规模线扩到多卡、多实例，以及显存放不下的 KV；[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)、[《输出在变》](/output-changes-sampling-and-structured-output.html)、[《模型适配》](/model-adaptation-architecture.html)、[《硬件解耦》](/hardware-abstraction-and-portability.html)看四种变化各停在哪一层——先是请求级的输入（multi-LoRA 与多模态）与输出（采样参数与结构化输出），再是部署级的模型与硬件；两者之间的[《线上调优》](/tuning-from-symptoms-to-parameters.html)把前面的机制合起来，从变差的指标找到该动的参数；[《vLLM 与 SGLang》](/vllm-vs-sglang.html)用同一套框架对照 SGLang，[《Serving Infra 的下一站》](/future-of-serving-infra.html)望向集群级的系统。各篇反复回到同一个请求算账：Llama-3-70B、8×H100、TP=8、2050 token prompt、生成 300 token。

本文不讲新内容，做三件事：

1. 把十八篇压成一张表与逐篇回顾；
2. 把贯穿全系列的几条线拎出来；
3. 给一套三段式的通关自测——判断与计算、跨篇综合、面试题。

各篇末尾的自测检验的是"这一篇读懂了没有"，这里检验的是"十八篇能不能连起来用"。各篇分头算的账——同一个请求的五笔账，以及一张各环节耗时量级的表——并排放在第三章第 1 节。

> **读完这十八篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是"读过"还是"掌握"了？[^q2]**

下图是整个系列的全景，箭头是**推导或前置上的依赖**（箭头尾端的结论被箭头头端当作前提），不是阅读顺序：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
%% 图：vLLM 系列全景：各篇之间的依赖
flowchart TB
    subgraph BASE["问题与全景"]
        direction LR
        V1["01 难在哪"] --> V2["02 怎样衡量"] --> V3["03 vLLM 整体架构"]
    end
    subgraph ONE["一个实例之内"]
        direction LR
        V4["04 从 messages 到 token"] --> V5["<b>05 Scheduler</b><br/>这一步给谁算"] --> V6["<b>06 KV Cache</b><br/>一切约束的源头"] --> V7["<b>07 GPU 执行</b><br/>每一步怎样更快"] --> V8["08 从 token 到响应"]
    end
    subgraph SCALE["往外扩"]
        direction TB
        V9["09 Multi-GPU"] --> V10["10 PD 分离"] --> V11["11 KV 分层与共享"]
    end
    subgraph REQ["请求在变"]
        direction TB
        V12["12 LoRA、多模态"] --> V13["13 采样、结构化输出"]
    end
    subgraph WIDE["放到更大的范围看"]
        direction TB
        V17["17 对照 SGLang"] --> V18["18 下一站"]
    end
    V14["<b>14 线上调优</b><br/>从症状到参数"]
    subgraph DEP["模型与硬件在变"]
        direction TB
        V15["15 模型适配"] --> V16["16 硬件解耦"]
    end
    BASE --> ONE
    ONE --> SCALE
    ONE --> REQ
    SCALE --> WIDE
    SCALE --> V14
    REQ --> V14
    REQ --> DEP
```

## 一、总览：系列回答的问题与主线

系列的一句话主张是：**LLM Serving 的本质，是围绕生成过程对请求、Token、计算资源和中间状态进行持续协调；vLLM 不是一堆优化技术的集合，而是一套围绕「动态请求 + KV 状态 + GPU 资源」构建起来的推理操作系统**。主线是总纲那条：问题定义 → 指标体系 → 系统全景 → 文本变成 token → 单机三个战场（调度 / 内存 / 执行）→ token 变回响应 → 多卡与集群扩展 → 输入与输出的变化 → 线上调优 → 模型与硬件适配 → 对照 SGLang → 未来演进。贯穿全系列的两条判断是：KV Cache 是一切约束的源头（它是唯一随时间增长的状态）；调度的单位是 token 不是 request。

| 篇 | 回答的问题 | 一句话结论 | 必记的数字 / 公式 |
|---|---|---|---|
| [第一篇：为什么 LLM Serving 比传统 DL 推理难](/why-llm-serving-is-hard.html) | 为什么不能沿用"一次前向、一次返回"？ | 一个请求要做几百次前向，步数事先不知道；KV 越积越多，占到请求结束；读 prompt 卡在计算、逐个生成卡在读显存；必须一起算，但 batch 受延迟目标和显存限制 | 每 token KV 320 KiB（每层 4 KiB）、请求 734 MiB<br/>权重每卡 17.6 GB<br/>拐点 295 FLOP/B<br/>Prefill 2050 token 算力下界 37 ms、Decode 一步带宽下界 5.3 ms<br/>batch 1 → 64 一步 5.3 → 7.1 ms，产出约 48 倍 |
| [第二篇：如何衡量一个 LLM Serving 系统](/how-to-measure-llm-serving.html) | 用哪些指标判断系统好不好？压测时要固定什么，结果才能比？ | 范围逐步放大：一个请求看 TTFT 和 ITL；很多请求看分位数；整个系统看 Goodput，只数按时做完的<br/>吞吐还在涨时，Goodput 可能已经掉了<br/>GPU 利用率 100% 只说明有 kernel 在跑 | TPOT = (E2E − TTFT) ÷ (N − 1)<br/>例子：TTFT 300 ms（排队 185、读 prompt 102）、TPOT 11.2 ms、E2E 3658 ms<br/>一步的请求 128 → 256：吞吐 +53%，TPOT 11.9 → 15.6 ms，越过 15 ms 的目标<br/>生成时带宽用七成、MFU 约一成；读 prompt 时 MFU 约四成<br/>每百万输出 token \$0.70 → \$0.27（64 → 256 个请求，按每卡每小时 \$2） |
| [第三篇：vLLM 整体架构与设计理念](/vllm-architecture-overview.html) | vLLM 由哪些模块和进程组成，各管什么？控制面和数据面怎样分开，之间传什么？做决定的部分用 Python 写，为什么不会拖慢 GPU？ | 三层对应三类进程：Frontend 层转换文本，Engine 层做决定，Worker 层做计算<br/>控制面与数据面分离：过界的只有 `SchedulerOutput` 和 `ModelRunnerOutput`，传 id，不传张量<br/>request id 说明是谁，block id 说明 K、V 在哪<br/>会变的部分留成接口：Executor、KVConnector、Attention Backend、Model、Platform | 2050 token 的 prompt、生成 300 个：转 300 圈，占 37 个 block（每个 64 个 token）<br/>进程数：EngineCore = DP 份数，每个带 TP × PP 个 Worker<br/>v0.6.0 优化之前，Llama-3-8B 在一张 H100 上只有 38% 的时间在 GPU 计算 |
| [第四篇：从 messages 到 token](/messages-to-tokens-chat-template.html) | 对话和工具怎样变成 token id？怎样拼才能复用 KV？模板配错会怎样？ | 全在 API Server 进程，引擎只看到 token id<br/>chat template 按模型训练时的格式拼文本<br/>历史每一轮都重新拼，逐个 token 相同才能复用 KV | Qwen2.5 例子共 232 token，工具占 132，排在最前面<br/>三次请求 166 → 211 → 232，第三次只算 40 个<br/>配错多数返回 200，用 `POST /tokenize` 检查 |
| [第五篇：Scheduler](/scheduler-batch-and-fairness.html) | GPU 这一轮到底给谁用、每个请求推进多少？ | 调度单位是 token：每步先服务 running（至少 1 token），再按 FCFS 准入 waiting，直到 token budget、`max_num_seqs` 或 KV block 用尽；waiting 分不到 block 只停止接纳，running 分不到才抢占队尾、之后重算 | 32K prompt、预算 8192、64 个 decode：切成 5 步，每步约 0.38 秒，不切要停约 1.5 秒<br/>预算 8192 时 500 个 decode 只用 6%，剩下的给 prompt<br/>50 GiB 的 KV 池最多同时放 553 个 2050 + 300 的请求，先于 `max_num_seqs` 1024 碰到<br/>抢占 = `running.pop()` + `num_computed_tokens = 0` + `prepend_request` |
| [第六篇：KV Cache](/kv-cache-memory-core.html) | 历史状态放哪、如何复用、何时释放？Prefix Cache 怎样查命中、先驱逐谁、什么负载让命中率塌掉？混合注意力模型怎样用 KV cache group 共用块池、省多少？KV 存 FP8 时 scale 从哪来、哪些后端支持、并发多多少？ | 显存是被"不确定性"浪费的：按块分页、块满才进 Prefix Cache（链式哈希 + `ref_cnt`）；让 KV 更小有系统 / 架构 / 数值三个正交层面<br/>命中从链头逐块查、上限 `num_tokens − 1`；空闲队列 LRU，同一请求链尾先走<br/>混合模型按规格分 KV cache group，页大小统一后共用一个 `BlockPool`，滑窗组只留窗口内的块，默认只在 prompt 末尾和公共前缀末尾可命中<br/>FP8 按张量的 scale 每层一对标量，checkpoint 没有就是 1.0 | 旧系统有效 KV 只占 20.4%–38.2%<br/>`block_size` 64、每卡一个 block 2.5 MiB<br/>2050 token 33 个 block，2000 token 的前缀命中 31 个，只算 66 个 token<br/>MHA 64 头 2.5 MiB → GQA-8 320 KiB → FP8 160 KiB（16 倍）<br/>Gemma-3-27B 7 个 group，32K 请求 15.5 GiB → 3.0 GiB（5.2×）<br/>FP8 每卡 KV 池 20,480 → 40,960 个 block，8K 请求并发 160 → 320 |
| [第七篇：GPU 执行](/gpu-execution-kernels-and-graphs.html) | `SchedulerOutput` 怎样变成 kernel 要的 `input_ids`、`slot_mapping`、`block_table`，一步之内 CPU 与 GPU 在哪里等谁？已经确定要算的 token 怎么算得更快？能不能少跑几轮 forward？ | 翻译层：`_update_states()` → `_prepare_inputs()` → attention metadata → 选 CUDA Graph / eager；`execute_model()` 全程异步，整步唯一的同步点在采样结果 D2H<br/>浪费只有四种：等 CPU 发指令（CUDA Graph）、等 HBM（FlashAttention、融合）、每个数太胖（量化）、轮次太多（投机解码）<br/>开编译时 CustomOp 走参考实现，Inductor 融原语，vLLM 的融合 pass 只补通信、手写算子与 KV 写入，且只在 PIECEWISE 切出的段内<br/>投机解码无损（拒绝采样保证分布不变），只把每步决定的位置数从 1 改成 1 + K：`1 + K` 进预算、`num_lookahead_tokens` 预留 KV、步后回滚 `num_computed_tokens` | Prefill 92 ms（40% MFU）占 3%、300 步 decode 3000 ms 占 97%<br/>一步约 10 ms，权重读取下界 5.3 ms<br/>capture sizes [1, 2, 4] + 8 步进到 256 + 16 步进到 512，默认 `FULL_AND_PIECEWISE`<br/>80 层切成约 81 段图<br/>18 个融合 pass 类，例子默认只开 all-reduce + RMSNorm，≤ 32 token 生效<br/>FP8 1979 vs BF16 989 TFLOPS<br/>投机临界点约 300 token / 步 / 卡：batch 1、接受长度 2.5 约 2.1×，batch 128 每步慢 1.9 倍 |
| [第八篇：从 token 到响应](/tokens-to-response-output-parsing.html) | token 怎样还原成文本、切成三个字段？怎样保证工具调用的格式？ | `output_handler()` 还原文本，每个请求一个 `generate()` 解析并发送<br/>不能确定的先不发：半个字、`stop` 字符串的开头、不完整的函数名<br/>tool parser 认的格式必须和模板教的一致 | `stop` 字符串长 n，末尾扣住 n − 1 个字<br/>20 个 token：第 9 步发函数名，第 13–18 步发参数，第 20 步发 `finish_reason`<br/>`required` 保证调用格式，`strict` 才保证参数符合 schema<br/>点名函数时 `finish_reason` 是 `stop` |
| [第九篇：Multi-GPU](/multi-gpu-scaling-strategies.html) | 一张卡不够时，模型和 KV 怎样分到多张卡上？要付出什么代价？ | 装得下就复制：DP<br/>装不下就切：TP 切每一层、PP 按层分成 Stage、EP 分 Expert、CP 按 token 切<br/>通信越频繁，卡要放得越近 | TP 每层 2 次 All-Reduce，80 层每步 160 次，留在机内 NVLink<br/>8 张卡：TP8 约 550 个请求，DP2×TP4 约 370 个<br/>PP4 单请求每 token 约 42 ms，TP4 约 10.5 ms<br/>总卡数 = DP × PP × PCP × TP，EP 与 DCP 不占额外的卡 |
| [第十篇：PD 分离](/prefill-decode-disaggregation.html) | Prefill 产生的状态怎么办、Decode 何时接管、D 满了 P 还收不收？ | 三个设计问题：计算如何拆、状态如何交接、系统如何协同<br/>"匹配不等于就绪"、"计算结束不等于块可回收"<br/>PD 不会自动产生全局调度器或分布式缓存管理器 | 每 token 320 KiB<br/>2050 token → 641 MiB（TP8 每 rank 80 MiB）<br/>400 Gb/s ≈ 50 GB/s：共享一条链路 13.4 ms、八路并行 1.7 ms，一步 decode 约 10 ms<br/>一个 2050 token 的 prompt：整段共置卡 102 ms，每步 512 个 token 卡 33 ms × 4 步，分离后 D 始终 10 ms<br/>D 侧状态 `WAITING_FOR_REMOTE_KVS`<br/>P 每秒算完 10.8 个 prompt，D 停住约 1 分钟就占满 P 的 KV 池 |
| [第十一篇：KV 分层与共享](/tiered-and-shared-kv-cache.html) | 显存留不住的 KV 放哪里？取回和重算哪个快？多个实例怎样共用？ | 三种处理：常驻、换出、丢弃重算<br/>块写满就拷到 CPU，查找从左往右、第一块哪里都没有就停<br/>块在磁盘上要先到 CPU，请求留在队列，GPU 照常算别人<br/>键是内容哈希，配置一致的实例可共用；路由把排队、取回、剩余计算一起算 | 2000 token 前缀（655 MB）：重算 89 ms，CPU 1.3 ms，50 GB/s 远端 13 ms，单块 SSD 94 ms<br/>固定开销 5 ms 时，走 RDMA 要 131 token 以上才合算<br/>`--kv-offloading-size`，默认只存 prompt 的块 |
| [第十二篇：请求形态的扩展](/request-shapes-multi-lora-and-multimodal.html) | 各带不同 LoRA、各带几张图时，「一个模型、一份权重、一串 token」的前提哪里不再成立？ | 三个假设不再成立：同一份权重、embedding 靠查表、相同前缀相同 KV<br/>LoRA 靠一个 kernel 处理全部 adapter + 槽位静态预分配 + 两级 LRU<br/>多模态靠 encoder 独立预算 + 占位符 + 布尔掩码覆盖<br/>两者都往块哈希加 `extra_keys` | 8 个 rank-16 槽位 ≈ 1.44 GB / 卡 = 15 个请求的 KV，与实际加载几个无关<br/>每步多 640 次 launch、FLOPs 只多约 0.3%<br/>一张图 576 / 1369 个 token，encoder 输出 9–21 MiB，KV 180–428 MiB（20 倍）<br/>`encoder_compute_budget` = `max(max_num_batched_tokens, 单项最大 token 数)` |
| [第十三篇：输出在变](/output-changes-sampling-and-structured-output.html) | 每请求不同的采样参数与 JSON / 语法约束在哪一层生效？为什么只动 logits 也要牵动调度器与 model runner，到多卡与 PD 下又落在哪一侧？ | 采样参数改分布本身，结构化输出改分布的支撑集；都不只改 Sampler，因为 `InputBatch` 是持久的、bitmask 要在调度器侧异步编译、与投机解码同开时要对每个 draft 位置逐个对账<br/>TP 下 logits all-gather 到每个 rank、各自采样（同一种子保证一致），`GrammarOutput` 广播给所有 worker，PP 在最后一个 stage 采样 | 一行 fp32 logits 513 KB<br/>penalties 每步两张 [B, V+1] int64 直方图<br/>bitmask 每行 16 KB（4008 个 int32），分配 `max_num_seqs` × (1 + K) 行 |
| [第十四篇：线上调优](/tuning-from-symptoms-to-parameters.html) | 一个指标变差了，怎样找到该动的参数？代价出现在哪里？上线以后看什么？ | 四道限制：入口、名额、每步预算、KV 池；先碰到哪一道就停在哪一道，调没碰到的那道没有用<br/>TTFT 拆成排队和读 prompt，ITL 分均值和 P99<br/>每个参数都是拿一个指标换另一个，默认值不会替你守住延迟目标 | 预算 2048 → 8192：总吞吐 +5%，卡顿 99 → 376 ms<br/>约 550 个请求装满 KV 池，那时 TPOT 约 24 ms；目标 15 ms 最多约 234 个，KV 用 fp8 约 468 个<br/>抢占一次重算 2300 个 token，约 104 ms<br/>入口上限 = TTFT 目标 × 每秒能读的 prompt token |
| [第十五篇：模型适配](/model-adaptation-architecture.html) | 模型剧变时引擎在哪一层吸收变化？ | 三层适配模型：模型层吸收结构变化、运行时层吸收状态表示变化（最贵）、算子层吸收执行方式变化；通用抽象扩大范围，特化 kernel 守住性能<br/>能力用 `Supports*` 协议声明，检查两次：启动时注册表在子进程里查类、写进 `_ModelInfo`；Worker 建好实例后用 `isinstance` 查 | 判断法：改了「算什么」→ 模型层，「状态长什么样」→ 运行时层，「怎么算」→ 算子层<br/>MLA = 512 维 latent + 64 维 RoPE key<br/>新模型 = 一个文件 + 注册 `ModelRegistry`，权重经 `WeightsMapper` / `AutoWeightsLoader` 映射<br/>新量化 = `QuantizationConfig` + `LinearMethodBase` 子类<br/>MTP 被拒的位置只回退 `num_computed_tokens`<br/>验收阶梯 10 级，每级只加一个变量 |
| [第十六篇：硬件解耦](/hardware-abstraction-and-portability.html) | 如何让芯片差异不渗进 Scheduler、KV Cache 与请求生命周期？ | 三句话：Serving 核心依赖抽象能力不依赖具体芯片<br/>Platform 是能力中心但不是所有底层组件的唯一父类<br/>Out-of-Tree 独立演进的前提是主仓库提供稳定契约 | 五层边界：Serving Core / 抽象契约 / 平台实现 / 硬件运行时 / Kernel<br/>`get_attn_backend_cls`、`get_device_communicator_cls`、`get_worker_cls`、`check_and_update_config`<br/>插件经 `vllm.platform_plugins` entry point 注册<br/>五条检查项 |
| [第十七篇：对照 SGLang](/vllm-vs-sglang.html) | 同一个请求在 SGLang 里走哪条路？哪些差异来自出发点、哪些只是时间差？ | vLLM「一个调度器 + 块」，SGLang「N 个相同的调度器 + 树」：前者把状态做成可序列化、可跨进程传递的单位，后者把状态做成调度器直接看见、直接利用的结构<br/>差异分三类：出发点（块 vs 树、1 份 vs N 份调度器）、定位（执行层 vs 带编排）、时间差<br/>按工作负载选，不按 benchmark | SGLang 每 TP rank 一份 Scheduler、与 ModelRunner 同进程，rank 0 收请求后广播<br/>先 prefill 后 decode，`PrefillAdder` 用 `new_token_ratio` 预估准入，`retract_decode` 批量撤回并调高 ratio<br/>`RadixCache` token 粒度（`page_size` 默认 1）、`lock_ref`、无锁叶子驱逐；`req_to_token` 矩阵对应 block table<br/>DP attention 要求 `dp_size == tp_size`；PD 两级队列 + `bootstrap_room`；benchmark 至少七个变量 |
| [第十八篇：Serving Infra 的下一站](/future-of-serving-infra.html) | Serving 会不会从模型执行器演化为分布式系统？vLLM 在哪？ | 会，且在发生：四个转变（手工配置 → 自动执行计划、本地缓存 → 分布式状态平面、单体推理 → 多阶段分布式执行、GPU 利用率 → Goodput / SLO / 成本）；vLLM 是执行引擎层 | 三个平面：计算 / 状态 / 调度<br/>OS 类比：vLLM = 内核里的调度器 + 内存管理器（请求 = 进程、KV 块 = 页），llm-d / Dynamo / Mooncake 一类 = 集群资源管理器<br/>契约 = KV 传输、能力发现、指标 |

Table: 十八篇的核心问题、结论与必记公式

### 1. 本文的章节安排

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：按主线分段，每篇一段结论、三条必记、一个常见误解 |
| 三 | 贯穿十八篇的五条线：同一个请求的五笔账与各环节耗时量级、KV Cache 是约束的源头、调度单位是 token、Prefill / Decode 两种 workload、边界与契约 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 5 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

每篇三样东西：一段结论、三条必记、一个常见误解。核心问题与数字已在第一章的表里，这里不再重复；要完整的推导回到各篇正文。

**问题与尺子（01–02）**

### 1. 第一篇：为什么 LLM Serving 比传统 DL 推理难？

难点不在"模型更大"，而在服务对象变了：从一次性、静态、可预测的前向计算，变成持续进行、动态变化、状态不断增长的自回归过程，输出长度和服务时长在到达时都未知。难点有四处：步数事先不知道；KV 越积越多，一直占到请求结束；读 prompt 和逐个生成瓶颈相反，却共用一批卡；必须把很多请求一起算，但 batch 受延迟目标和显存两道上限约束。

- 贯穿全系列的例子：Llama-3-70B（80 层、GQA-8、head_dim 128）、8×H100 TP=8、2050 token prompt + 300 输出；每 token 每层 KV 4 KiB、80 层 320 KiB、请求约 734 MiB、权重每卡 17.6 GB。
- H100 拐点约 295 FLOP/B：Prefill 2050 token 算术强度约 2050、算力下界 37 ms；Decode batch=1 读 17.6 GB、下界 5.3 ms。
- Decode batch 1 → 64 → 256：5.3 → 7.1 → 12.6 ms；batch 256 时 KV 读取 24.6 GB 已超过权重本身。每步不超过 10 ms 时，最多约 160 个请求。

**常见误解**："LLM 推理难是因为参数多"——参数多只让每步更慢，真正的难点是服务模型的改变。

### 2. 第二篇：如何衡量一个 LLM Serving 系统

**核心问题**：用哪些指标判断系统好不好？压测时要固定什么，结果才能比？

量的范围一步步放大。一个请求有两种等待：第一个字用 TTFT，后面的字用 ITL；TPOT 是 ITL 的平均值，会盖住卡顿。很多请求放在一起看分位数，P50 说明平常，P99 说明最慢的那部分人。整个系统看 Goodput：每秒有多少请求同时满足各项延迟目标。带宽利用率、MFU 和成本用来找原因，不用来下结论。

- TTFT 从发出请求算起，包含网络、分词和排队，不等于读 prompt 的时间。例子里 300 ms 的 TTFT，排队占 185 ms，读 prompt 只有 102 ms。
- 299 个间隔里有 4 次 102 ms 的卡顿，TPOT 只从 10 ms 变成 11.2 ms，看 ITL 才能发现。ITL 的 P99 是「最慢的 1% 的字」，不是「最慢的 1% 的用户」。
- Goodput 按请求计，TTFT、TPOT 要**同时**达标，不能分开算达标率再相乘。
- 一步的请求从 128 加到 256，吞吐多 53%，TPOT 从 11.9 ms 变成 15.6 ms。目标是 15 ms 时，Goodput 从接近 100% 掉到 0。
- 压测固定四个条件：输入输出长度、到达方式、前缀缓存冷热、请求数；测一组请求速率，而不是一个点。

**常见误解**："GPU 利用率 95% 说明系统高效"——它只说明有 kernel 在跑。生成时卡在读显存，算力只用一成左右是正常的。

**一台机器：全景、一头一尾与三个战场（03–08）**

### 3. 第三篇：vLLM 整体架构与设计理念

**核心问题**：vLLM 由哪些模块组成，各自管什么、不管什么？决定「算什么」的部分和真正「去算」的部分怎样分开，一个请求又怎样穿过它们？

这一篇是概要设计，用 4+1 视图看同一批模块：逻辑视图讲职责，进程视图讲跑在哪，开发视图讲代码在哪，部署视图讲怎样落到 GPU 上，场景视图用一个请求把前四个对一遍。

一个请求这样走：文本在 API Server 变成 token id，经 ZMQ 进 EngineCore 排队；每一步由 Scheduler 决定给谁算、算几个，Executor 把结果交给所有 Worker，`GPUModelRunner` 准备输入、跑前向、选出 token，再由一个 Worker 交回。EngineCore 更新状态、接着排下一步，同时把 token id 发回 API Server 变成文字。这一篇只到模块一级，各进程内部的循环和调用栈在[《Scheduler》](/scheduler-batch-and-fairness.html)、[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《从 token 到响应》](/tokens-to-response-output-parsing.html)里。

- **例子**：prompt 2050 个 token、生成 300 个，中间那一圈转 300 次。第 1 圈算 2050 个、拿 33 个 KV 块，后面每圈算 1 个，结束时归还 37 块。
- **三类进程**：API Server 管文字，EngineCore 做决定，Worker 做计算。调度结果写一次，每个 Worker 都读；结果只由一个 Worker 交回。
- **控制面与数据面分离**：控制面在 CPU 上，只处理 request id、token id、block id；数据面在 GPU 上，只处理权重、激活和 KV Cache。所以消息大小和模型大小无关，共用一段前缀不用搬 KV，调度状态只有一份。
- **两个 id**：request id 对上两边的请求，block id 对上 KVCacheManager 的记录和显存。ref_cnt 和 hash 不出 EngineCore，所以 Worker 不知道前缀有没有命中。
- **CPU 不拖慢 GPU**：GPU 算这一步时，CPU 已经排好下一步。前提是 CPU 排一步比 GPU 算一步快，小模型、高并发时未必成立。
- **进程数**：EngineCore 的个数等于 DP 份数，每个带 TP × PP 个 Worker；单卡时 Worker 就在 EngineCore 进程里。

**常见误解**："用不用 Ray 是两种执行模型"——`RayExecutorV2` 继承 `MultiprocExecutor`，只换了拉起 Worker 的方式。

### 4. 第四篇：从 messages 到 token：chat template 与请求渲染

请求在 API Server 进程里走六步：校验、整理消息、套模板、分词、展开图片、组装，引擎只收到 token id。chat template 是模型作者随权重发布的，规定了训练时的对话格式：轮次用什么标记、工具写在哪里。vLLM 只负责找到它、套上它。

- **例子**：Qwen2.5-7B-Instruct，5 条消息加 1 个工具是 232 个 token，不带工具只有 100 个。
- **复用 KV**：每次请求都把历史重新拼一遍，和上次逐个 token 相同才能复用，而且只有写满的块算数（默认每块 64 个）。同一段对话的三次请求是 166、211、232 个 token，第三次复用 192 个。两个工具换个顺序，就只剩第一块能用。
- **配错了**：工具从不被调用、答非所问、停不下来、思考开关不起作用，多数返回 200。用 `POST /tokenize` 看拼出来的 token。

**常见误解**："模板配错会报错"——服务端没开工具解析会返回 400，parser 缺少必需的 token 会启动失败，其余多半是 HTTP 200。

### 5. 第五篇：Scheduler：GPU 这一轮到底给谁用？

Scheduler 在 Token Budget 与 KV Cache 的双重约束下，每一轮动态决定哪些请求执行、每个推进多少 token。它没有"prefill 阶段"与"decode 阶段"，调度单位是 token：每步先服务 running（每请求至少 1 token），再从 waiting 按 FCFS 准入，直到 `max_num_batched_tokens`、`max_num_seqs` 或 KV block 用尽。Continuous Batching、Chunked Prefill、Mixed Batch、投机解码由此统一：一个请求这一轮推进 256、1 或 5 个 token 只是同一模型的不同取值。

- 每个请求这一步最多还能算 `num_tokens_with_spec + num_output_placeholders − num_computed_tokens` 个。`num_tokens_with_spec` 是到现在为止已有的 token 数，每采样一个加 1，不是预先定好的最终长度；该不该停，采样之后才判断。
- 2050 token、`long_prefill_token_threshold` 512 → 512 × 4 + 2 五段；budget 2048、`max_num_seqs` 256 时 256 个 decode 只用 12.5% 预算：decode 为主的在线服务，决定 batch 的往往是 `max_num_seqs` 或 KV，不是 budget。
- waiting 请求分不到 block，只是停止接纳；running 请求分不到 block，才按 LIFO 抢占 running 队尾、重算而非 swap：`running.pop()` + `num_computed_tokens = 0` + `prepend_request`；抢占后本轮不再接纳 waiting。`RequestStatus` 状态机里 PREEMPTED 的请求回 waiting 队列（FCFS 在队头，PRIORITY 按优先级插入），排队时也可能被取消。
- watermark 默认是 0，只在接纳时起作用：给正在跑的请求留几个 block，减少反复抢占，代价是新请求的首 token 晚一点。
- token budget 是延迟与吞吐的旋钮：大 → TTFT 低、吞吐高、TPOT 抖；小 → TPOT 稳、TTFT 长。

**常见误解**："新请求进不来就会抢占别人"——抢占只由 running 里缺 block 的请求触发，被抢的是队尾最晚进来的那个，也可能就是它自己。

### 6. 第六篇：KV Cache：LLM Serving 的第一号内存问题

**核心问题**：历史状态放在哪、如何复用、何时释放？Prefix Cache 怎样查命中、显存紧张时先驱逐谁、什么样的负载会让命中率塌下去？一个模型里有几种注意力时，怎样用 KV cache group 共用一个块池、能省多少？把 KV 存成 FP8 时 scale 从哪来、哪些后端支持、并发能多多少？

显存不是被模型吃掉的，是被不确定性浪费掉的——按最坏情况预留连续显存，旧系统有效 KV 只占 20.4%–38.2%。PagedAttention 把 KV 切成固定大小的块，用多少申请多少、块间不要求相邻：`KVCacheManager` 管每请求的块列表、`BlockPool` 管空闲块与引用计数、Block Table 做逻辑到物理的映射；块只有写满才进 Prefix Cache，键是链式哈希。让 KV 更小有系统（分页、前缀复用、分层存储）、架构（GQA / MLA）、数值（FP8）三个正交层面。

Prefix Cache 的命中由 `find_longest_cache_hit()` 从链头逐块查哈希表、第一块未命中就停，上限是 `num_tokens − 1`（最后一个 token 必须重算出 logits）；命中的块若还在空闲队列里，也要算进本次分配的容量。驱逐顺序是 LRU，同一请求归还的块链尾先走，没写满的块直接插到队首。命中率塌掉的五种负载：前缀开头不稳定、工作集比块池大（LRU 轮转下接近零命中）、高负载时能当缓存的空闲块少、抢占与前缀无感的多实例路由、粒度是整块。混合模型按层的规格分成若干 KV cache group，页大小统一后共用一个 `BlockPool`，滑窗组每步把窗口外的块换成 `null_block` 归还，默认只在 prompt 末尾和公共前缀末尾留下可命中的一个窗口，所以几个请求共用前缀时，第三个请求才开始命中。KV 量化里 `fp8` 是按张量：每层一对 `k_scale` / `v_scale` 标量从 checkpoint 读，没有就是 1.0；H100 默认的 FlashAttention 只接受 `fp8` / `fp8_e4m3`，per-token-head 只有 Triton 后端。

- `block_size` 64、TP8 每卡每 token 40 KiB → 一个 block 2.5 MiB；2050 token 33 个 block；2000 token 的 system prompt 有 31 个写满的 block（1984 个 token）命中，最后 16 个要重算——复用粒度是 block。
- MHA 64 头 2.5 MiB → GQA-8 320 KiB → FP8 160 KiB，缩 16 倍；MLA 每 token 每层 (512 + 64) × 2 B ≈ 1.1 KB vs 4 KB；KV 占比 70B 12.5%、8B 25%、DeepSeek-V3 约 2%。
- 分层存储带宽：HBM 3.35 TB/s、CPU DRAM 约 200 GB/s（PCIe Gen5 64 GB/s）、NVMe 约 7 GB/s。
- Prefix Cache 上限：2048 token 的 prompt 与缓存完全一致，也只能命中 `2047 // 16 = 127` 块；每卡约 131 万 token 的池，64 份 32K 文档轮转（210 万 token）时命中接近 0。
- Gemma-3-27B：10 层全注意力 + 52 层窗口 1024 → 7 个 KV cache group，叠在同一段显存的 10 段上；一个 32K 请求不区分窗口 15.5 GiB，窗口感知约 3.0 GiB（5.2×）。
- FP8 KV：Llama-3-70B / 8×H100 每卡约 50 GiB 的池从 20,480 个 block 变成 40,960 个，8K 上下文并发 160 → 320；2,350 token 的请求 553 → 1,107，被 `max_num_seqs` 默认的 1,024 截住。

**常见误解**："Prefix Cache 的键是本块 token 的哈希"——同样 16 个 token 在不同前缀后 K、V 不同，必须链式哈希；"`ref_cnt` 归零就失去内容"——归零只是进空闲队列尾，哈希仍在、可再被命中；"块池装不下全部前缀时，装得下的那部分照样命中"——按顺序轮转访问时 LRU 恰好在每段前缀再被用到之前把它逐出，命中率接近 0。

### 7. 第七篇：GPU 执行：如何让每个 Token 算得更快？

**核心问题**：调度器交出来的 `SchedulerOutput` 只说「哪个请求本轮推进多少 token」，它怎样变成 kernel 要的 `input_ids`、`slot_mapping`、`block_table`？一步之内 CPU 与 GPU 在哪里等谁？在已经选定的请求和 token 上，GPU 如何把每一步计算做得更快？能不能让 forward 的轮数变少？

forward 之前先过一层翻译：`GPUModelRunner.execute_model()` 的前半段用 `_update_states()` 增量同步跨步常驻的 `InputBatch`，`_prepare_inputs()` 拼出 `input_ids` / `positions` 并由 Triton kernel 从 block table 算出 `slot_mapping`，`_build_attention_metadata()` 告诉 kernel 每个请求能读哪些块，最后选 CUDA Graph 还是 eager。`slot_mapping` 是[《KV Cache》](/kv-cache-memory-core.html)分块存储的产物，`block_table` 是 Prefix Cache 共享的产物，Graph / eager 的选择是 CUDA Graph 形状约束的落地处。时序上 `execute_model()` 全程异步入队，整步唯一的 CPU 等 GPU 点在 `sample_tokens()` 的 `_bookkeeping_sync()`；开 async scheduling 后连它也移到独立 copy stream 上。

落到 GPU 上浪费只有四种形态——等 CPU 发指令、等 HBM 送数据、搬的每个数太胖、轮次本身太多——四类手段一一对应：CUDA Graph、FlashAttention 与算子融合、量化、投机解码。CUDA Graph 成立的条件是单个 kernel 的 GPU 时间短于 CPU 提交时间，所以基本只对 decode 有意义，代价是图内形状固定、按 `cudagraph_capture_sizes` 分桶向上 pad；FlashAttention 与融合优化的是同一个量——HBM 流量。融合有两条来路：不开编译时模型文件直接调手写的融合 kernel；默认开编译时 `custom_ops` 为 `none`、IR 优先级为 `["native"]`，图里是参考实现，由 Inductor 融成 Triton kernel，`PostGradPassManager` 在 IR lowering 之前跑的融合 pass 只补 Inductor 融不了的组合（all-reduce + RMSNorm、被手写量化断开的 RMSNorm + 量化、KV 写入），而且 pass 在 PIECEWISE 切开之后逐段运行，跨切口的组合融不了。混合模型里的线性注意力层（Qwen3-Next 的 Gated DeltaNet）另有一套算子：每请求每层只存一份定长状态，decode 用递归 kernel 原地读写，prefill 用块长 64 的分块算子（五个 kernel 按块并行、一个沿块串行），FULL CUDA Graph 只覆盖 decode，投机解码靠 `num_spec + 1` 个状态槽代替回滚。投机解码让轮数变少：draft 提出 K 个候选、target 一次 forward 验证 `1 + K` 个位置，拒绝采样保证输出分布与逐个采样相同，所以它是无损的性能手段；但它不只改采样器——调度器改三处（`1 + K` 进预算、`num_lookahead_tokens` 预留 KV、步后回滚 `num_computed_tokens`），model runner 的 logits 变成 `[num_reqs + Σ drafts, V]`，"纯 decode batch"的定义随之变成每请求 `1 + K` 个 token。

- 账本：Prefill 2050 token ≈ 92 ms（40% MFU）占 3%，300 步 decode ≈ 3000 ms 占 97%，一步实测约 10 ms、权重读取下界 5.3 ms。
- capture sizes = [1, 2, 4] + range(8, 256, 8) + range(256, max + 1, 16)；五种 `CUDAGraphMode`，默认 `FULL_AND_PIECEWISE`，PIECEWISE 在 attention 与 KV 写入处切、80 层约 81 段图；上界省 20%、实测 5%–15%。
- 编译期融合：`vllm/compilation/passes/fusion/` 13 个文件、18 个 pass 类，O2 下例子（BF16、TP=8、H100）只开 `AllReduceFusionPass`，FlashInfer 工作区 0.5 MiB ÷（8192 × 2 B）= 32 token，编译区间切成 `[1, 32]` 与 `[33, max_num_batched_tokens]`，只在前者生效；打开 `fuse_attn_quant` 或序列并行会清空 `splitting_ops`、`FULL_AND_PIECEWISE` 降成 `FULL`。
- Gated DeltaNet 层（Qwen3-Next）：每请求每层状态 32 × 128 × 128；prefill 2050 token = 33 块，串行 33 步而不是 2050 步；H100 上 prefill 默认用 FlashInfer 的实现，其余平台回落到随源码分发的 FLA Triton kernel。
- Llama-70B 权重 FP16 140 GB → FP8 / INT8 70 GB → INT4 35 GB；H100 FP8 1979 vs BF16 989 TFLOPS。
- 投机解码临界点约 300 token / 步 / 卡：batch × (1 + K) 超过它验证不再免费；batch 1、K=3、接受长度 2.5 约 120 步 ≈ 1450 ms、约 2.1×，batch 128、K=3 每步慢 1.9 倍、吞吐反降；EAGLE / MTP 为拿 hidden state 主动少命中一块 prefix cache（`drop_eagle_block`）。

**常见误解**："CUDA Graph 把 forward 融成一个超级 kernel"——图只记录 kernel 序列一次重放，减少的是 launch 开销与间隙，每个 kernel 内部时间不变，与 `torch.compile` 正交。"开了编译，融合都是 vLLM 的 pass 做的"——默认配置下融合 pass 大多关着，归一化、激活和量化由 Inductor 在原语上融合，pass 只补通信与手写算子那几处。"投机解码总能加速"——batch 过临界点后步数减 2.5 倍、每步慢 1.9 倍，吞吐下降；"它打破了 token 依赖"——依赖在 draft 模型内部照样串行。

### 8. 第八篇：从 token 到响应：流式还原与工具调用解析

引擎每步把新 token id 发给 API Server 进程。全局一个 `output_handler()` 把 token 还原成文本，每个请求再有一个 `generate()` 解析并发送。先按 `</think>` 的 token id 切出思考（初始状态要看 prompt 末尾），再从剩下的文本里找工具调用，其余是 `content`。

- **什么时候不发**：一个字的字节没到齐；末尾可能是 `stop` 字符串；函数名还没写完。所以 chunk 数和 token 数对不上。
- **例子**：20 个 token 的工具调用，第 9 步发函数名，第 13–18 步发六段参数，第 20 步发 `finish_reason: "tool_calls"`。
- **格式写坏时**：不报错。非流式请求整段退回 `content`，流式请求可能已经发出了函数名和参数。
- **怎样保证**：在采样时加约束。`required` 和点名函数保证调用格式；工具标 `strict: true`，或服务端设 `--tool-strict-level parameter`，参数才一定符合 schema。

**常见误解**："配了 tool parser 就保证工具调用格式合法"——tool parser 只能从写好的文本里找，默认的 `auto` 什么都不保证。"`required` 能保证参数正确"——它只保证调用格式和 JSON 合法，参数符合 schema 要靠 `strict`。

**多卡、集群与 KV 分层（09–11）**

### 9. 第九篇：Multi-GPU：一张卡不够时如何扩展？

加卡有两种用法：装得下、只是不够快，就复制整份模型（DP）；装不下，就把一份模型切开（TP、PP、EP、CP）。几种可以叠加，总卡数是 DP × PP × PCP × TP。

- **DP**：每个副本有自己的 Scheduler 和 KV 池。请求按负载分发，不看前缀，所以前缀缓存互不可见。
- **TP**：每一层都切，先 Column Parallel、再 Row Parallel，softmax 和 SiLU 留在本卡算；KV 按 Head 切开，单个请求变快。每层 2 次 All-Reduce，80 层每步 160 次，下一层要等它做完，所以留在一台机器里。
- **PP**：按层分成 Stage，每个 microbatch 在 Stage 边界只传一次 `hidden_states`，适合跨机器。单个请求不会变快，要同时放几个 microbatch 才能填满各个 Stage，最慢的 Stage 决定多久出来一个。
- **EP**：把完整的 Expert 分到所有副本的卡上。默认用 All-Gather 收齐 Token、各算各的 Expert、再 Reduce-Scatter；卡多了改成 All-to-All。所有副本必须一起走每一步，没有请求也要跑 dummy batch。
- **CP**：PCP 让几张卡分着读 prompt，省时间不省显存；DCP 让几张卡分着存 KV，省显存不加卡。
- **通信慢时**：先看卡怎样连、通信库选了什么，再用 nccl-tests 分清是网络的问题还是应用的问题。

**常见误解**："TP 让单请求延迟按卡数线性下降"——每卡计算量减少，但每层两次 all-reduce 都要等，卡越多占比越大。"PP 能让单个请求更快"——一个 token 仍要走完全部的层，PP 提高的是能装多大的模型。"MoE 的 DP 副本各跑各的"——打开 EP 后，每个 MoE 层都要所有卡到场。

### 10. 第十篇：PD 分离：从资源混部走向计算解耦

多卡之后的下一级扩展是多实例。PD 分离不是把一个服务拆成两个，而是同时改变计算、调度和状态的边界，要回答三个设计问题：计算如何拆——共置有两种干扰（长 prompt 拖长本步 → ITL 尖峰；长生成占 KV → 新请求进不来），分离移除直接竞争，代价是权重 / 容量共享减少、多了交接；状态如何交接——`KVConnector` 契约，scheduler 侧决定传哪些块，worker 侧注册、握手、传输、轮询，NIXL pull 是 D 分好块后从 P RDMA READ；系统如何协同——路由、KV Affinity、容量配比、背压与故障恢复。两句话："匹配不等于就绪"、"计算结束不等于块可回收"。

- Llama-3-70B 每 token 320 KiB；2050 token → 641 MiB，TP8 每 rank 80 MiB；400 Gb/s ≈ 50 GB/s：共享一条链路 13.4 ms、八路独立 1.7 ms；一步 decode 约 10 ms，共享链路时传输比一步还长，必须与计算重叠。
- D 侧多一个状态 `WAITING_FOR_REMOTE_KVS`；P 待交接 KV：22200 tok/s × 0.2 s ≈ 1.4 GiB，D 停住约 1 分钟就占满 P 的 KV 池，网络等待变成显存占用。
- P 靠租约回收源块（默认 30 秒，D 发心跳续期）；租约快到期时 D 放弃读取，按加载失败处理。路由、P/D 配比和整体背压不在 vLLM 里，由外部系统负责。
- TP8 → TP2 要重组布局（`compute_tp_mapping()`），GQA 复制可去重、MLA latent 在 rank 间复制可选一个源。

**常见误解**："PD 分离后尾延迟被彻底消除"——D 内部的长短上下文干扰、通信、抢占仍在；"P 的 prefix cache 命中率能乘进网络节省"——P 命中省的是计算，D 没有这些 KV 仍要传。

### 11. 第十一篇：KV 分层与共享：显存放不下的 KV 去哪里

显存留不住的 KV 有三种处理：常驻、换出、丢弃重算。等得越久、上下文越长，换出越合算。vLLM 抢占时重算；前缀被驱逐时默认丢弃，打开 KV offloading 后 CPU 上有一份副本。块写满就异步拷出去，驱逐时不用再搬。查找从左往右逐块进行，块在磁盘上要先搬到 CPU，这期间请求留在等待队列。块的键是内容哈希，所以配置一致的实例能读同一份副本，路由把排队、取回和剩余计算的时间加起来选实例。

- 2000 token 的前缀约 655 MB（8×H100，每卡 82 MB）：重算约 89 ms；CPU 约 1.3 ms；50 GB/s 的远端内存约 13 ms；7 GB/s 的单块 SSD 约 94 ms，与重算打平。
- 取回和重算的时间都随长度成比例增长，短前缀输在固定开销上：固定开销 5 ms 时，走 RDMA 要 131 个 token 以上才合算。
- 二级层（`fs`、`obj`、`p2p`）不能直接碰显存，都要经过 CPU；直连走 `FSOffloadingSpec`。并行度不同的实例要共享，得开 `canonical_layout`。

**常见误解**："开了 offloading，抢占就变成换出"——抢占仍是重算，只是恢复时能从 CPU 取回已经拷出去的块；"CPU 里有就一定命中"——前缀必须从头连续，中间断一块，后面的都用不上。

**请求级变化与线上调优（12–14）**

### 12. 第十二篇：请求形态的扩展：multi-LoRA 与多模态

**核心问题**：当一个 batch 里的请求各带不同的 LoRA、各带几张图片时，「一个模型、一份权重、一串 token」的前提哪里不再成立？vLLM 怎样处理，代价是多少？

执行链路有三个隐含假设，每个对应一章：

- **batch 内所有 token 乘同一份权重**：multi-LoRA 让它不成立。一个 kernel 处理全部 adapter（Triton `lora_shrink` / `lora_expand` 按排序后的行号 gather），adapter 权重放在启动时分配好的槽位里，CPU 和 GPU 各一层 LRU。
- **输入 embedding 靠查表**：多模态让它不成立。encoder 有独立的预算和缓存；图片位置先放占位 token，再用布尔掩码盖上 encoder 输出。
- **相同的 token 前缀 KV 就相同**：两者都让它不成立。块哈希的 `extra_keys` 里要加 adapter 的名字与路径、图片哈希与偏移。

两者都要求模型类声明能力（`SupportsLoRA`、`SupportsMultiModal`），这套声明机制在[《模型适配》](/model-adaptation-architecture.html)里。放到[《PD 分离》](/prefill-decode-disaggregation.html)上，P 和 D 都要有同样的 adapter；图片只在 prefill 时用到，encoder 还可以单独成一个池。

- 8 个 rank-16 槽位 ≈ 1.44 GB / 卡 = 15 个请求的 KV，与实际加载几个 adapter 无关；每个 LoRA 层每步多两次 launch，一步多 640 次，FLOPs 只多约 0.3%。
- 一张图：LLaVA 类 576 token、Qwen2-VL 类 1369 token；encoder 输出 9–21 MiB，但 KV 180–428 MiB。贵的是 KV，不是 encoder 输出。
- encoder 每步的计算预算和 cache 大小默认都是 `max(max_num_batched_tokens, 单个图片或视频的最大 token 数)`，单位是 embedding 数（Qwen2.5-VL 默认 114,688，即一段 14 帧视频）；cache 可以用 `--encoder-cache-size` 调大。一张图必须整体编码，预算不够就把 `num_new_tokens` 截到图之前，这是 Token Budget 模型的第一个例外。
- 更新 adapter 权重要换一个新路径：键里只有名字和路径，原地覆盖后，旧权重算出的 KV 仍会命中。

**常见误解**：「只加载一个 adapter 就只占一个槽的显存」——槽位按 `max_loras × max_lora_rank` 在启动时分配；「多模态贵在 ViT」——贵在图片占位 token 的 KV。

### 13. 第十三篇：输出在变：采样参数与结构化输出

**核心问题**：同一个 batch 里，有的请求要 `top_p=0.9` 加重复惩罚，有的要求输出必须是合法 JSON——这些按请求不同的输出约束在哪一层生效？为什么只动 logits 的功能也要牵动调度器与 model runner，到了多卡与 PD 部署下又落在哪一侧？

采样参数改分布本身，结构化输出改分布的支撑集——它们改的是"输出什么"，所以属于变化段；投机解码不改输出，留在[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)。两者都不只改 Sampler：`InputBatch` 是持久的，温度、top-p 等是 batch 维张量、按请求向量化而不是循环，penalties 要统计每个请求的历史输出、每步把它搬上 GPU；结构化输出在调度器侧异步编译 grammar（编译完之前请求不进调度），每步按请求填一张 bitmask、在采样前把非法 token 打成 −∞，与投机解码同开时 bitmask 要对每个 draft 位置逐个对账、被拒位置的语法状态回退。多卡与 PD 下：TP 下词表分片的 logits 经 all-gather 到每个 rank，每个 rank 各自打掩码、采样，靠同一个随机种子得到同一个 token，只有 `output_rank` 回传；`GrammarOutput` 经 executor 广播到所有 worker；PP 在最后一个 stage 采样、结果广播回其他 stage；PD 分离后 P、D 两侧各编译一次 grammar，两段编译都落在 TTFT 上。

- 一行 fp32 logits ≈ 513 KB，Sampler 本身可忽略；真正有成本的是 penalties（每步两张 [B, V+1] int64 直方图）与 per-request seed。
- bitmask int32、每行 16 KB（4008 个 word），分配 `max_num_seqs` × (1 + K) 行；贵在 CPU 编译与每步填 bitmask，GPU 只有一个打 −∞ 的 kernel。
- 每个 TP rank 都打掩码、都采样，结果一致靠同一个随机种子；结构化输出的异步编译与 `external_launcher` 互斥——多卡让"每个 rank 做同样的事"成为硬约束，而采样参数与 grammar 引入的是 per-request 的差异。

**常见误解**："结构化输出只是采样器里加一道过滤"——grammar 编译在调度器侧、请求要等编译完才进调度，bitmask 的行序还要随投机解码的 draft 数重排；"采样参数不同的请求不能放进同一个 batch"——参数是 batch 维张量，同一个 batch 里逐行生效。

### 14. 第十四篇：线上调优：从症状到参数

**核心问题**：一个指标变差了，怎样找到该动的参数？动了以后，代价会出现在哪里？上线以后看哪些指标？

一个请求会碰到四道限制：入口、名额（`max_num_seqs`）、每步预算（`max_num_batched_tokens`）和 KV 池。先碰到哪一道，就停在哪一道，去调没碰到的那道，什么都不会变。所以先从指标判断碰到了哪一道：TTFT 拆成排队和读 prompt，ITL 分清均值高还是只有 P99 高。找到参数以后先算账，因为每个参数都是拿一个指标换另一个。动完再看同一组数，没有变好就改回去。

- 预算 2048 → 8192：总吞吐从 20.3k 到 21.4k（+5%），正在生成的请求最长一次卡顿从 99 ms 变成 376 ms。
- H100 上 `max_num_seqs` 默认 1024，这个例子碰不到：约 550 个请求就装满 KV 池，那时 TPOT 约 24 ms。目标 15 ms 最多约 234 个；KV 改用 fp8 约 468 个，代价在精度。
- 抢占是退出后重算：生成到第 250 个 token 时被抢占，要重读 2300 个 token，约 104 ms。偶尔一次没关系，一直有就要扩大 KV 池或减少名额。
- NVIDIA 卡上 `gpu_memory_utilization` 默认就是 1.0：vLLM 预热后按实测剩余的显存定 KV 池，手动设低只会白白少掉一块。
- 服务端指标和 `vllm bench` 差四处：TTFT 不含网络；ITL 每步记一次；排队只算第一次；没有 Goodput。

**常见误解**："KV 用量 95% 该告警"——用量高说明显存没有浪费。要告警的是用量贴近 1，同时一直有抢占。

**部署级变化：模型与硬件（15–16）**

### 15. 第十五篇：模型适配：如何跟上变化极快的模型世界？

输入与输出是请求级的变化，模型与硬件是部署级的变化——实例启动时就定下，引擎要在接口层把它们隔离开。模型变化在三层里按性质吸收，让变化停在尽可能高、尽可能窄的层：结构变化（新 attention 变体、激活、MoE 路由）用模型层吸收——模型文件用共享的 `LinearBase`、`Attention`、`FusedMoE` 拼装，新模型 = 一个文件 + 注册 `ModelRegistry`；状态表示变化（MLA、滑窗、SSM、混合模型）触及运行时层——`KVCacheSpec` 让每层声明 cache 形态，这是最贵的一层；执行方式变化（量化、新 kernel）停在算子层——`QuantizationConfig` + `LinearMethodBase` 子类、Attention Backend。

- 判断法：改了「算什么」→ 模型层；「状态长什么样」→ 运行时层；「怎么算」→ 算子层。
- MLA 的 KV = 512 维 latent + 64 维 RoPE key，触及 `KVCacheSpec`、块大小换算、专用 backend、吸收 / 非吸收两条路径；MTP 引入"暂存状态 vs 提交状态"，但在 vLLM 里它只是同一个 checkpoint 解析出的第二个模型类（`DeepSeekMTP`），加上调度器按接受数回退 `num_computed_tokens`——被拒位置的 KV 留在原地，下一步按 `slot_mapping` 直接覆盖，不恢复 block table。
- 接入链路分两个时间点：引擎主进程只解析配置、查注册表，不 import 模型文件；Worker 进程才 import 模型类、建结构、经 `AutoWeightsLoader` + `WeightsMapper` 装权重。能力协议也检查两次：启动时注册表在子进程里查类、写进 `_ModelInfo`（不支持 PP 却开了 PP，启动即报错），Worker 建好实例后用 `isinstance` 查（要不要包 LoRA 层、挂 EPLB）。新模型的验收阶梯 10 级，每级只加一个变量。
- 适配机制的演进：硬编码 → Monkey Patch → Custom Op → IR；通用抽象扩大范围，特化 kernel 守住性能。`custom_ops` 恰好一个基调（`all` / `none`）加 `+名字` / `-名字`，用 Inductor 编译时默认 `none`、不编译时 `all`；IR 算子在 CUDA 上编译时默认优先级 `["native"]`、不编译时 `["vllm_c", "native"]`。

- 能力用 Protocol 声明（`SupportsLoRA`、`SupportsMultiModal`、`SupportsPP` 等）而不是继承树；[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)的 LoRA 与多模态路径就是由这些声明启用的。

**常见误解**："新模型能跑就是适配完成"——能跑是起点，高效、稳定、可维护地运行才是目标；"MoE 要往 `SchedulerOutput` 里加路由字段"——路由在 forward 里由 `FusedMoE` 完成，调度器看不到专家。

### 16. 第十六篇：硬件解耦：如何不让芯片差异污染 Serving 核心？

让芯片差异停在最底层，靠多层边界：Serving Core（Scheduler、KVCacheManager、请求生命周期）只依赖抽象能力；抽象契约（`Platform`、Attention Backend、通信组件、Worker 接口）定义能力而不定义实现；平台实现各自满足契约。三句话：Serving 核心依赖抽象能力而不依赖具体芯片——调度器问「一块 KV 多少字节、能不能 CUDA Graph」，不问「是不是 NVIDIA」；Platform 是硬件能力中心但不是所有底层组件的唯一父类；Out-of-Tree 独立演进的前提是主仓库提供稳定契约。

- `Platform` 四类方法：设备与内存、能力选择（`get_attn_backend_cls`、`get_device_communicator_cls`、`get_worker_cls`）、配置校正（`check_and_update_config`）、运行时细节。
- 新硬件最少提供：`Platform` 子类、Worker / ModelRunner（或复用）、至少一个 Attention Backend、device communicator、算子；经 `vllm.platform_plugins` 注册；五层边界：Serving Core / 抽象契约 / 平台实现 / 硬件运行时 / Kernel。
- 五条检查项：核心里有没有 `is_cuda()` 一类判断；能力能否查询；不支持的配置能否启动时失败；插件能否独立演进；是"能跑"还是"跑得好"。

**常见误解**："Attention Backend 是 Platform 的子类"——是被派发的独立实现树，否则组合爆炸。

**对照与演进（17–18）**

### 17. 第十七篇：vLLM 与 SGLang：同一个请求穿过两套 Serving 系统

**核心问题**：把前面各篇的框架用到 SGLang v0.5.18 上，同一个请求在两边各走哪条路；哪些差异来自出发点、哪些来自定位、哪些只是时间差；什么工作负载更适合谁。

**结论**：vLLM 是「一个调度器 + 块」，SGLang 是「N 个相同的调度器 + 树」。进程上，vLLM 的 Scheduler 与 KVCacheManager 在 EngineCore 进程、`SchedulerOutput` 经共享内存队列发给被动的 WorkerProc；SGLang 每个 TP rank 一个 Scheduler 进程、内含 TpModelWorker 与 ModelRunner，rank 0 收请求后广播、所有 rank 做相同决策，`ScheduleBatch` 直接变成 `ForwardBatch`。调度上，vLLM 一个 token 预算、无阶段、事后逐个抢占；SGLang 先组 prefill batch 否则 decode、`PrefillAdder` 用 `new_token_ratio` 预估未来 KV 做准入、`retract_decode` 事前批量撤回并把 ratio 调高。KV 上，块哈希表 + `ref_cnt` + LRU 空闲队列 vs 基数树 + `lock_ref` + 无锁叶子驱逐，前者可序列化给 `KVConnector`，后者能被 `lpm` / `dfs-weight` 调度与同批前缀检测直接利用。PD 分离一边是 `KVConnector` 钩子加外部 proxy，一边是 P / D 各两级队列加原生 Rust 网关。差异分三类：出发点（短期不变，选型最该看）、定位（执行层 vs 带编排）、时间差（下一个版本就可能抹平）。

**必记**：

- 调度默认：vLLM `max_num_batched_tokens` 8192 / 2048 按硬件、`max_num_seqs` 1024 / 256；SGLang `max_prefill_tokens` 16384、`chunked_prefill_size` 2048 ~ 16384 按显存档位、`schedule_policy` 默认 `fcfs`（另有 `lpm`、`dfs-weight`、`lof`、`priority`）。
- KV 粒度：vLLM 块 16 token、哈希链 `sha256`；SGLang `page_size` 默认 1，`req_to_token` 是 `[max_running_requests, max_context_len]` 的 `int32` 矩阵。
- 重叠：vLLM `async_scheduling` 无冲突选项时默认开；SGLang overlap scheduler 默认开，`FutureMap` 按 `req_pool_idx` 中转上一轮采出的 token，下一轮 `input_ids` 留空、forward 入口再取。
- 多卡：SGLang DP attention 要求 `dp_size == tp_size`、`attn_tp_size = tp_size / dp_size / cp_size`；两边都有 EPLB，SGLang TBO 对应 vLLM DBO（`dbo_decode_token_threshold` 32）。
- benchmark 至少七个变量：模型、硬件、输入 / 输出长度分布、并发、prefix cache 命中率、attention / 采样 backend、默认值；用自己的 trace、同一口径配置、`vllm bench serve` 与 `sglang.bench_serving` 各测一遍。

**常见误解**："SGLang 有 RadixAttention 所以 prefix cache 更强、vLLM 没有"——vLLM V1 默认开 prefix caching，差别是块粒度 vs token 粒度、调度器能否利用命中信息，不是有无。另一个："两边都是 continuous batching，调度一样"——vLLM 没有 prefill / decode 阶段、SGLang 有 `forward_mode`，抢占与撤回的时机、粒度、反馈都不同。

### 18. 第十八篇：Serving Infra 的下一站：从模型执行器到分布式智能操作系统

会从执行器演化为分布式系统，而且已经在发生：请求正从一次函数调用变成持续数分钟甚至数小时的分布式任务（超长上下文、多轮、工具调用、多模态），核心问题变成三个平面——计算在哪执行、状态存在哪、请求如何被调度迁移恢复。四个转变：手工配置 → 自动执行计划；本地缓存 → 分布式状态平面；单体推理 → 多阶段分布式执行（PD、encoder 池、draft 池、多模型级联）；GPU 利用率 → Goodput、SLO 与成本联合优化。vLLM 在其中是执行引擎层。

- 分层：模型与编译层 → Serving Runtime → Inference State Plane → 分布式调度与编排层 → 硬件基础设施。
- 自动执行计划要定的量：TP / PP / DP 度、PD 池比例、batch 与 token budget、量化、投机开关与 K、KV 预算；状态平面的新问题：目录一致性、传输 vs 重算、块的生命周期与所有权。
- OS 类比：vLLM = 内核里的调度器 + 内存管理器（请求 = 进程、KV 块 = 页）；llm-d / Dynamo / Mooncake 一类 = 集群资源管理器；契约 = KV 传输、能力 / 容量发现、统一指标与事件。

**常见误解**："vLLM 会长成整个 Serving OS"——它是执行层，完整系统需要更多组件。

## 三、贯穿全系列的几条线

### 1. 一个请求的五笔账与各环节耗时量级

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)定下的例子（Llama-3-70B、8×H100、TP=8、2050 + 300 token）是全系列的度量衡。《为什么 LLM Serving 难》算出每 token 320 KiB、请求 734 MiB、权重每卡 17.6 GB、Prefill 算力下界 37 ms、Decode 带宽下界 5.3 ms；[《Scheduler》](/scheduler-batch-and-fairness.html)把 2050 按 512 切成 5 段；[《KV Cache》](/kv-cache-memory-core.html)把每张卡上的 92 MiB 切成 37 个 2.5 MiB 的 block，其中 system prompt 的 31 个可共享；[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)把时间账算成 92 ms + 3000 ms，解释了为什么优化都在 Decode 侧，并在这条账上加投机解码（120 步 ≈ 1450 ms、2.1×）；[《Multi-GPU》](/multi-gpu-scaling-strategies.html)加通信（每步 160 次 all-reduce，共 2.5 MiB）；[《PD 分离》](/prefill-decode-disaggregation.html)算 KV 跨节点搬一次（2050 token 641 MiB、13.4 ms）；[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)加 LoRA 槽位（1.44 GB / 卡 = 15 个这样的请求）与一张图（KV 184–438 MB）；[《输出在变》](/output-changes-sampling-and-structured-output.html)加 logits（513 KB 一行）。

其中五笔账并排放在下表：

| 篇 | 这个请求在这一篇遭遇了什么 | 数字 |
|---|---|---|
| 六 | 它的 KV 被切成块存放；system prompt 那 31 个写满的 block 可被后续请求复用 | 37 个 block / 734 MiB |
| 五 | 它没有"prefill 阶段"，只是被持续发放 token 额度，直到追平 2050 | 若 chunk=512 则分 5 段 |
| 七 | 97% 的时间花在 300 次逐 token 的 decode 上 | 92 ms + 3000 ms |
| 九 | 每生成一个 token，要在 8 张卡之间合并 160 次，一共 2.5 MiB | 只算传输约 0.01 ms，时间主要花在 160 次启动和等待上 |
| 十 | 若拆成 PD 两池，它的 641 MB KV 要跨节点搬一次 | ≈ 13 ms |

Table: 贯穿全系列的请求在各篇遭遇了什么

最后一行按整个请求的 2050 token × 320 KB ≈ 641 MiB 算；[《PD 分离》](/prefill-decode-disaggregation.html)算出共享一条 400 Gb/s 链路要 13.4 ms。**同一个请求，五个视角，五笔完全不同的账。** 没有哪一个数字能单独说明问题，但它们合在一起就是系统的全貌。

上面的账都按贯穿全系列的 70B / 8×H100 口径。换一个最常见的单卡口径，一次请求每个环节的量级如下。

**测试口径**（不写清口径的耗时表没有意义）：Llama-2-7B、FP16、A100 80GB 单卡（HBM 带宽约 2.0 TB/s）、TP=1、prompt 512 tokens、无 prefix cache 命中、CUDA Graph 开启。**换任何一个条件，下面的数字都会变。**

| 环节 | 典型耗时 | 说明 |
|---|---|---|
| Tokenization | 0.1–0.5 ms | CPU，可忽略 |
| `Scheduler.schedule()` | 0.01–0.1 ms | Python，随请求数增长 |
| CPU→GPU 输入拷贝 | 0.01–0.05 ms | PCIe DMA，数据量极小 |
| Kernel Launch | ~2–5 μs/个 | Decode 一步数百个（7B / 32 层）；开 CUDA Graph 后合并为 1 次 |
| Prefill（512 tokens） | 5–15 ms | Compute-bound，GEMM 主导 |
| **Decode 一步（batch=1）** | **8–12 ms** | Memory-bound，下界由权重读取决定 |
| **Decode 一步（batch=32）** | **10–18 ms** | **注意：不是 ×32** |
| 权重读取 | ≈ 6.6 ms | 13.5 GB ÷ 2.0 TB/s，**batch=1 时 decode 耗时的大头** |
| KV Cache 读取 | 随上下文线性增长 | 512 ctx 时很小；32K ctx 时会反超权重成为主导 |
| Sampling | 0.01–0.1 ms | GPU kernel |
| GPU→CPU token 拷贝 | ~5 μs | 数据量极小 |
| Detokenization | 0.01–0.05 ms | CPU，可忽略 |

Table: 各环节的典型耗时量级（Llama-2-7B / A100 单卡）

各环节分别在这些篇里展开：tokenize / detokenize 与调度、拷贝的位置见[《vLLM 整体架构》](/vllm-architecture-overview.html)，`Scheduler.schedule()` 见[《Scheduler》](/scheduler-batch-and-fairness.html)，H2D 拷贝、kernel launch、CUDA Graph 与采样见[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)，API Server 里的 detokenize 协程见[《从 token 到响应》](/tokens-to-response-output-parsing.html)。派生指标（定义见[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）：

| 指标 | batch=1 | batch=32 | 说明 |
|---|---|---|---|
| TTFT | 10–20 ms | 随排队增加 | ≈ queueing + prefill |
| TPOT | 8–12 ms | 10–18 ms | ≈ 一次 decode 步 |
| 系统吞吐 | ~100 tok/s | **~2000 tok/s** | batch 放大的是这一行 |

Table: 派生指标在 batch=1 与 batch=32 下的量级

看环节耗时表里**加粗的那两行 decode**：batch 从 1 涨到 32，单步耗时只从 ~10 ms 涨到 ~15 ms，**远不是 32 倍**——因为那 13.5 GB 权重无论 batch 多大都只需要从 HBM 读一遍，32 个请求把这笔固定成本摊薄了。

这正是[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)那条吞吐-延迟权衡曲线的微观解释，也是 Continuous Batching 全部收益的来源：**在 memory-bound 区间，增大 batch 几乎是免费的吞吐。** 直到 batch 大到让 KV Cache 读取或计算本身成为新瓶颈为止——那时曲线才会掉头。

顺带澄清一个常见误解：**ITL 不等于 `TPOT × batch`。** 稳态下 ITL 约等于 TPOT；它真正的意义在于反映**波动**——当一个长 prompt 的 chunked prefill 插进来、或者发生抢占时，个别 token 的间隔会出现尖峰。所以优化 ITL 靠的是稳定调度，不是缩小 batch。

这条线的方法论是：所有毫秒级、GB/s 级数字都是理论下界或量级估算（总纲的"版本与硬件基线"），用于建立判断，不是 benchmark——文中每个性能数字都只是量级示意，真正可迁移的是判断方法。

### 2. 全系列的对象总表：谁创建、活在哪一侧、活多久、谁能看见

十八篇各有一张对象表，合起来就是下面这一张。绝大多数「为什么会这样」的问题，答案都在某一行的「活在哪一侧」或「谁能看见」里：

| 对象 | 谁创建 | 活在哪一侧 | 活多久 | 谁能看见 | 哪几篇讲它 |
|---|---|---|---|---|---|
| 模型权重分片 | 启动时按并行度切分加载 | 每张卡的显存 | 整个实例 | 全部请求共享 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html)<br/>[《模型适配》](/model-adaptation-architecture.html) |
| KV 池与其中的块 | 启动时按剩下的显存一次性划好 | 每张卡的显存 | 整个实例；块在其中反复分配与归还 | 一个块的内容只有引用它的请求看得见；前缀相同可共用 | [《KV Cache》](/kv-cache-memory-core.html) |
| 前缀哈希表与空闲块队列 | 块写满时按内容登记 | 调度进程的 CPU 侧 | 跨请求，直到块被逐出 | **只有调度器**——执行侧不知道某块是命中来的还是刚算的 | [《KV Cache》](/kv-cache-memory-core.html)<br/>[《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| 请求对象的权威副本 | 请求进入引擎时创建 | 调度进程 | 从入队到终态释放 | 调度器；执行侧只有一份靠增量同步的镜像 | [《vLLM 整体架构》](/vllm-architecture-overview.html)<br/>[《Scheduler》](/scheduler-batch-and-fairness.html) |
| 执行侧的镜像与它的槽位 | Worker 首次见到该请求时领一个 | Worker 进程 | 到请求结束；槽位在此期间不变，结束后归还 | 只有本 Worker；调度器不知道槽位号 | [《vLLM 整体架构》](/vllm-architecture-overview.html)<br/>[《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| 这一轮的调度结果 | 每步 `schedule()` 末尾打包 | CPU 侧，经共享内存广播 | **一步** | 本步全部 Worker | [《Scheduler》](/scheduler-batch-and-fairness.html)<br/>[《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| 这一轮的 token 预算 | 每步开头置为上限，边分边减 | 调度进程里的一个局部变量 | **一步**，函数返回即消失 | 只有 `schedule()` 自己 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| CUDA Graph 与它那块固定输入 buffer | 启动时按若干档每步 token 数分别录制 | 每张卡的显存 | 整个实例 | 每步按 token 数选一档重放 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| adapter 的 GPU 槽位 | 启动时按上限一次分配好，空着也占 | 每张卡的显存 | 整个实例；里面的内容按最久未用换出 | 同一步里用同一个 adapter 的请求 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| encoder 的输出 | prefill 前现算，按图片哈希记账 | 张量在显存，账在 CPU 侧 | 这张图的占位 token 全部 prefill 完就可以清掉；没被挤出之前可以复用 | 本实例的请求可按哈希共用 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| 编译好的 grammar 与每步的掩码 | 调度进程异步编译；掩码每步现填 | **调度进程的 CPU 侧** | grammar 比请求长（同 schema 可复用）；掩码一步 | 只有调度器 | [《输出在变》](/output-changes-sampling-and-structured-output.html) |
| 两个输出解析器的流式状态 | API 进程为每个请求各建一份 | **API Server 进程** | 整个请求 | 只有 API 进程；EngineCore 另有一份 reasoning parser 实例，只用来决定输出约束从哪个 token 开始 | [《从 token 到响应》](/tokens-to-response-output-parsing.html) |
| PD 分离里 P 侧的源块 | P 侧 prefill 写入后继续保留 | **P 实例的显存** | 到 D 通知读完——比 P 侧的请求活得久 | P 持有，D 按描述符按字节片段读 | [《PD 分离》](/prefill-decode-disaggregation.html) |
| CPU、磁盘上的 KV 副本 | 块写满后异步拷出 | **CPU 内存、文件或对象存储** | 跨请求，直到被淘汰；磁盘上的可以比实例活得久 | 按内容哈希查找；共享存储上的别的实例也能读 | [《KV 分层与共享》](/tiered-and-shared-kv-cache.html) |
| 平台对象（硬件能力的统一入口） | 启动最早阶段探测得到 | **每个进程各一份** | 整个进程 | 核心代码只通过它提问，不直接认芯片 | [《硬件解耦》](/hardware-abstraction-and-portability.html) |

Table: 全系列的对象、生命周期与可见范围

从这张表能直接读出四条结论：

1. **「活多久」只有三档**：整个实例（权重、KV 池、CUDA Graph、adapter 槽位、平台对象）、整个请求（请求对象、镜像、解析状态）、一步（调度结果、预算、掩码）。跨档的只有两个特例——KV 块在实例级的池子里按请求级的节奏分配，PD 分离的源块由对端决定何时释放。
2. **「谁能看见」的分界线就是进程边界**。引用计数、块哈希、队列顺序、grammar 状态全部留在调度进程，过了边界只剩整数；文本只在 API 进程里存在。所以「执行侧能不能利用某个信息」这个问题，查一下这一列就有答案。
3. **显存里住着五样长期对象**：权重、KV 池、CUDA Graph、adapter 槽位、激活峰值。它们互相挤占，而其中只有 KV 池是「越大越好」的——这就是启动参数之间那些反直觉的联动的来源。
4. **真正的 KV 张量从头到尾没动过**。分页、复用、驱逐、抢占、PD 交接，改的都是 CPU 侧那些块对象的字段和块号列表（例外有两个：PD 分离里跨机器的那次拷贝，和 KV 分层里在显存与 CPU 之间的拷贝）。

### 3. KV Cache 是一切约束的源头

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)说它是唯一随时间增长的状态，决定并发上限、上下文上限与抢占时机，并算出 batch 256 时 KV 读取 24 GB 已超过权重——KV 不只是容量问题也是带宽问题。[《Scheduler》](/scheduler-batch-and-fairness.html)的 Admission Control、Watermark、LIFO 抢占全部由"KV 块够不够"触发，Token Budget 解决"算多少"，KV 解决"能不能装下"。[《KV Cache》](/kv-cache-memory-core.html)是它的正面：分页消灭内部碎片，Prefix Cache 让重算变便宜（这反过来解释了《Scheduler》为何选重算不选 swap），GQA / MLA / FP8 从源头缩小它。

[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的投机解码要为 draft 预留 `num_lookahead_tokens`、拒绝后回滚 `num_computed_tokens`；EAGLE 为拿 hidden state 主动少命中一块。[《Multi-GPU》](/multi-gpu-scaling-strategies.html)里 KV 跟着切法走：TP 按 head、PP 按层、CP 按 token 段、DP 各自一池且 prefix cache 不共享。[《PD 分离》](/prefill-decode-disaggregation.html)整篇是 KV 的交接：数据量、布局、就绪与回收时机、待交接 KV 变成显存占用；[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)让它离开显存后还能取回来，也能给别的实例用。[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)一张图真正贵的是它的 KV 而非 encoder 输出，LoRA 与图片都要往块哈希里加键；[《模型适配》](/model-adaptation-architecture.html)最贵的适配是状态表示变化（`KVCacheSpec`）。[《Serving Infra 的下一站》](/future-of-serving-infra.html)说任何"未来方向"最后都撞回这堵墙。

### 4. 调度的单位是 token，不是 request

[《Scheduler》](/scheduler-batch-and-fairness.html)的空转图把问题量化：静态 Batch 的 48 个槽位只有 27 个有效，Continuous Batching 可以用满 48 个。同一篇再给出完整模型：每步先 running 后 waiting，每个请求只决定"这一轮推进多少 token"，prefill 与 decode 只是取值不同，Continuous Batching、Chunked Prefill、Mixed Batch、投机解码是同一模型的四种取值。[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)的 token budget 旋钮解释了 TTFT 与 TPOT 之间的权衡。

[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)把取值推广到 `1 + K`："纯 decode batch"的定义随之变成每请求 `1 + K` 个 token，预算截断 draft 会让 batch 掉出 FULL 图。[《PD 分离》](/prefill-decode-disaggregation.html)在 D 侧多了一个等待远端 KV 的状态，请求就绪后才进入可调度集合。[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)给出这个模型的第一个例外——一张图必须整体编码，encoder 预算不够就把 `num_new_tokens` 截到图之前——以及 `max_loras` 这个新的准入约束；[《输出在变》](/output-changes-sampling-and-structured-output.html)的结构化输出请求在 grammar 编译完之前同样不进入可调度集合。[《Scheduler》](/scheduler-batch-and-fairness.html)在源码里找到这句话的原文：调度器没有严格的 prefill / decode 阶段，每请求让 `num_computed_tokens` 追赶 `num_tokens_with_spec`。

### 5. Prefill 与 Decode：两种 workload 的一条主线

[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)建立判断：Prefill compute-bound（算术强度约 2050，是拐点 295 的约 7 倍），Decode memory-bound（约 1 FLOP/B）。[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)由此把指标映射到阶段：TTFT 归 Prefill 与排队，TPOT / ITL 归 Decode。[《Scheduler》](/scheduler-batch-and-fairness.html)的 Chunked Prefill 与 Mixed Batch 是把两种 workload 塞进同一个 step 的办法；[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的四种浪费几乎全在 Decode 侧（97% 的时间），CUDA Graph 基本只对 decode 有意义，权重量化直接减半 decode 带宽，激活量化更利于 Prefill 的 GEMM，投机解码一节算出 memory-bound 与 compute-bound 的分界约 300 token / 步 / 卡，投机解码只在分界之下"免费"。

[《PD 分离》](/prefill-decode-disaggregation.html)是这条线的终点：当共置干扰与配置耦合超过共享节省时，把两种 workload 分到两个资源域——P 偏大 batch、高 TP 追 TTFT，D 偏大并发、大 KV 池追 TPOT——但它同时提醒"Prefill compute-bound、Decode memory-bound 是起点不是定律"，Prefill batch 太小用不满算力，大 batch Decode 也能形成高效 GEMM。[《Serving Infra 的下一站》](/future-of-serving-infra.html)把 encoder 池、draft 池、多模型级联都归入"多阶段分布式执行"，理由相同：各阶段的最优硬件与配置不同。

### 6. 边界与契约：让变化停在该停的层

[《vLLM 整体架构》](/vllm-architecture-overview.html)先画出控制面和数据面的分界、三类进程和它们之间的两道边界，Executor 把"进程怎么起"与"一轮怎么执行"分开；[《PD 分离》](/prefill-decode-disaggregation.html)的 `KVConnector` 是跨实例的状态交接契约，两侧 Scheduler 仍局部自治；[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)、[《输出在变》](/output-changes-sampling-and-structured-output.html)的请求级变化（LoRA、图片、采样参数、grammar）随请求进来，靠请求对象上的字段、块哈希的键和 batch 维的张量逐请求处理；[《模型适配》](/model-adaptation-architecture.html)、[《硬件解耦》](/hardware-abstraction-and-portability.html)的部署级变化在实例启动时定下——《模型适配》把模型变化分到模型 / 运行时 / 算子三层，用 Protocol 契约表达能力，《硬件解耦》把硬件差异压到五层边界之下，Serving Core 只问能力不问芯片；[《Serving Infra 的下一站》](/future-of-serving-infra.html)说 vLLM 与上层系统之间的契约（KV 传输、能力发现、指标）是最活跃的演进点。同一个方法论贯穿：先问变化的性质（算什么 / 状态长什么样 / 怎么算 / 在哪个设备 / 在哪个实例），再决定它该停在哪一层。

| 概念 | 出现的篇 | 关系 |
|---|---|---|
| 贯穿全文的请求（320 KiB、734 MiB、5.3 ms） | 一、二、五、六、七、九、十、十二、十三、十四 | 一定下度量衡<br/>各篇各算一笔账<br/>本文第三章第 1 节并排复盘 |
| KV Cache 作为约束 | 一、五、六、七、九、十、十一、十二、十四、十八 | 一提出<br/>五被它触发抢占<br/>六管理并缩小它<br/>七投机解码的预留与回滚<br/>九随切法分布<br/>十交接<br/>十一放到显存之外、跨实例共用<br/>十二加哈希键<br/>十四是四道限制里最常先碰到的一道<br/>十八撞回这堵墙 |
| token 级调度 | 一、五、七、十、十二、十四 | 一提出问题<br/>五给模型并在源码里找到原文<br/>七推广到 1 + K<br/>十加等待远端 KV 的状态<br/>十二给第一个例外<br/>十四算每步预算的账 |
| Prefill / Decode 两种 workload | 一、二、五、七、十、十八 | 一建立判断<br/>二映射到指标<br/>五混批<br/>七 97% 在 decode、投机解码的分界<br/>十拆成两池<br/>十八推广为多阶段 |
| Prefix Cache | 五、六、七、九、十、十一、十二 | 五让重算变便宜<br/>六给机制<br/>七 EAGLE 少命中一块<br/>九 DP 副本间不共享<br/>十 P 命中不等于 D 免传<br/>十一被驱逐后还能取回<br/>十二加 `extra_keys` |
| CUDA Graph 的形状约束 | 七、十、十二 | 七分桶捕获、`1 + K` 改变纯 decode 定义<br/>十 D 实例用 FULL_DECODE_ONLY<br/>十二按有无 LoRA 各录一套 |
| 工具调用的格式 | 四、八、十三 | 四的模板把格式教给模型<br/>八的 tool parser 按同一种格式去抠<br/>十三用语法约束保证它 |
| 边界与契约 | 三、七、十、十五、十六、十八 | 三的控制面 / 数据面与进程边界<br/>七的翻译层<br/>十的 `KVConnector`<br/>十五的三层适配<br/>十六的五层硬件边界<br/>十八的层间契约 |

Table: 贯穿十八篇的概念及其关系

```mermaid
%% 图：KV Cache 是唯一随时间增长的状态：准入、并发上限、PD 交接、decode 每步时间都由它决定
flowchart TB
    KV["<b>KV Cache</b><br/>唯一随时间增长的状态（一、六）"]
    ADM["准入 / 抢占 / Watermark（五）"]
    CAP["并发上限 = KV 池 ÷ 每请求 KV（一、六）"]
    XFER["PD 交接的数据量与就绪时机（十）"]
    STEP["decode 每步时间 = 权重读取 + KV 读取（一、七）"]
    SHRINK["GQA / MLA / FP8 缩小每 token KV（六、十五）"]
    PREFIX["Prefix Cache 与 extra_keys（六、十二）"]
    SPEC["投机解码 lookahead 预留与回滚（七）"]
    KV --> ADM
    KV --> CAP
    KV --> XFER
    CAP --> STEP
    SHRINK --> KV
    SPEC --> KV
    PREFIX --> ADM
```

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| LLM 推理难是因为模型大 | 参数多只让每步更慢；难点是服务对象从一次前向变成持续生成过程 | 四处难点：步数不知道、KV 越积越多、两种步骤瓶颈相反、必须一起算又不能无限加 | [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html) |
| 最大 batch 就是目标 | batch 增大抬高 TPOT、尾延迟与 KV 压力 | 在 TTFT / TPOT 的 SLO 下选执行规模，超 SLO 的吞吐不算 Goodput | [《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)、[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html) |
| ITL 等于 TPOT × batch | 稳态下 ITL 约等于 TPOT；batch 从 1 到 32，7B / A100 单步只从 ~10 ms 涨到 ~15 ms | ITL 反映的是波动：chunked prefill 插入、抢占会造成尖峰，优化靠稳定调度而不是缩小 batch | [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)、[本文第三章第 1 节](#1-一个请求的五笔账与各环节耗时量级) |
| TTFT 等于 Prefill 时间 | TTFT 从客户端发出请求起算，含排队、调度等待、首 token 采样与网络 | TTFT 高先看 waiting 队列、`max_num_seqs`、抢占次数、长 prompt 独占 budget | [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)、[《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| GPU 利用率高 = 系统高效 | 利用率只说 SM 上有 kernel；decode memory-bound 时 MFU 只有几个百分点 | 看带宽利用率、每步时间对下界的比值、Goodput | [《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)、[《Serving Infra 的下一站》](/future-of-serving-infra.html) |
| vLLM 与 SGLang 谁更快有定论 | 一张吞吐图至少藏着模型、硬件、长度分布、并发、命中率、backend、默认值七个变量，两边每周发版 | 按工作负载选：前缀共享高偏 SGLang，异构硬件与外部编排生态偏 vLLM；用自己的 trace 同口径压测 | [《vLLM 与 SGLang》](/vllm-vs-sglang.html) |
| Scheduler 先跑 prefill 阶段再跑 decode 阶段 | Scheduler 没有阶段，只有"这一轮给这个请求推进多少 token" | Continuous Batching、Chunked Prefill、混合批次、投机解码是同一模型的四种取值 | [《Scheduler》](/scheduler-batch-and-fairness.html) |
| `/metrics` 的数应该和 `vllm bench` 对得上，Goodput 也能从直方图算 | 服务端 TTFT 不含网络、ITL 每步记一次、排队只算第一次；直方图把 TTFT、TPOT 分开统计，回不到单个请求 | TTFT 差几毫秒是正常的；Goodput 要在网关或请求日志里逐请求算 | [《线上调优》](/tuning-from-symptoms-to-parameters.html#2-和压测的数为什么对不上) |
| TTFT 高就调大 `max_num_seqs` | 名额没用完时，调大它什么都不会变；卡在 KV 池时，放进来的请求更多，抢占更频繁 | 先看碰到了入口、名额、预算、KV 池里的哪一道，再动管那一道的参数 | [《线上调优》](/tuning-from-symptoms-to-parameters.html) |
| 抢占重算一定很贵，应该 swap | Prefix Cache 让前缀块大多还在缓存，重算远低于理论最坏；swap 要 PCIe 拷贝且管理复杂 | V1 主要用重算：`num_computed_tokens = 0`，恢复时只算未命中的部分 | [《Scheduler》](/scheduler-batch-and-fairness.html)、[《KV Cache》](/kv-cache-memory-core.html) |
| Prefix Cache 按 token 复用 | 块只有写满才进缓存，键是链式哈希 | 复用粒度是块：2000 token 命中 31 个 block，最后 16 个 token 要重算 | [《KV Cache》](/kv-cache-memory-core.html) |
| CUDA Graph 把 forward 融成一个超级 kernel | 图只记录 kernel 序列一次重放，减少的是 launch 开销与间隙 | 每个 kernel 内部时间不变；与 `torch.compile` 正交 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| 开了 `torch.compile`，算子融合都是 vLLM 的融合 pass 做的 | 默认 `custom_ops` 为 `none`、IR 优先级为 `native`，`fuse_norm_quant`、`fuse_act_quant` 都关着 | Inductor 在参考实现的原语上融合；pass 只补 all-reduce、手写算子、KV 写入，且不能跨 PIECEWISE 切口 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html) |
| 投机解码总能加速、打破了 token 依赖 | 依赖在 draft 内部照样串行；batch × (1 + K) 超约 300 后验证不再免费 | batch 1 接受长度 2.5 约 2.1×；batch 128 每步慢 1.9 倍、吞吐反降 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html#七投机解码一步产出多个-token) |
| TP 卡数翻倍单请求延迟减半 | 每层两次 all-reduce，下一层要等它做完 | TP 只放 NVLink 内<br/>跨机用 PP<br/>DP 是最外层的吞吐倍增器 | [《Multi-GPU》](/multi-gpu-scaling-strategies.html) |
| MTP / 投机解码的回滚是事务，要恢复 block table、释放候选写下的块 | 调度时 draft 已进预算、KV 已按 `num_lookahead_tokens` 预留槽位，验证后不调用任何撤销接口 | 只把 `num_computed_tokens` 减去被拒个数；被拒位置的 KV 留在原地，下一步按 `slot_mapping` 直接覆盖 | [《GPU 执行》](/gpu-execution-kernels-and-graphs.html#5-scheduler-与-kvdraft-进预算预留-lookahead-槽位按拒绝数回退)、[《模型适配》](/model-adaptation-architecture.html#3-mtp从单步生成到可验证的多步执行) |
| 配了 `--tool-call-parser` 就保证工具调用格式合法 | tool parser 只能从写好的文本里找。JSON 写坏时，非流式请求整段退回 `content`，流式请求可能已经发出一部分，都是 HTTP 200 | 在采样时约束：`required`、点名函数保证调用格式，工具标 `strict: true` 才保证参数符合 schema；模板教的格式还必须和 tool parser 配对 | [《从 messages 到 token》第六章](/messages-to-tokens-chat-template.html#六模板和模型不配时会怎样)、[《从 token 到响应》第六章](/tokens-to-response-output-parsing.html#六格式写坏了怎么办) |
| 只加载一个 LoRA 就只占一个槽 | 槽位按 `max_loras × max_lora_rank` 在启动时一次分配 | 8 个 rank-16 槽位约 1.44 GB / 卡，与实际加载几个无关 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| 多模态贵在 ViT encoder | encoder 输出只有 9–21 MiB，prefill 完就可以清掉 | 图片占位 token 的 KV 180–428 MiB、20 倍、伴随请求全程 | [《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html) |
| Attention Backend 应该继承 Platform | 一个平台多个 backend，接口与平台无关，继承会组合爆炸 | Platform 按条件派发一个类；backend 有独立实现树 | [《硬件解耦》](/hardware-abstraction-and-portability.html) |
| PD 分离 = 把两个阶段部署到两台机器；分离后干扰彻底消失 | 共置 / 分离描述资源域，不描述物理位置；D 内部干扰仍在 | 三个设计问题：计算如何拆、状态如何交接、系统如何协同；匹配不等于就绪 | [《PD 分离》](/prefill-decode-disaggregation.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. Llama-3-8B（32 层、8 个 KV head、head_dim 128、BF16）每 token 的 KV 多大？一个 8192 token 的请求峰值 KV 多大？

   <details markdown="1"><summary>答案</summary>

   每层 2 × 8 × 128 × 2 B = 4 KB，32 层 128 KB / token（70B 的 320 KB 是 80 层）；8192 × 128 KB = 1 GB。对照[《KV Cache》](/kv-cache-memory-core.html)的表：8B 的 KV 比例是 25%，70B 是 12.5%。

   </details>

2. `block_size = 64`、Llama-3-70B TP8：一个 4096 token 的 prompt 要几个块？每卡这个请求的 KV 多大？

   <details markdown="1"><summary>答案</summary>

   4096 / 64 = 64 个 block，正好整除、没有块内浪费；每卡每 token 40 KiB，4096 × 40 KiB = 160 MiB。做 PD 分离时，每个 rank 要传的就是这么多（[《PD 分离》](/prefill-decode-disaggregation.html)）。

   </details>

3. Llama-3-70B TP8 在 H100 上，权重改成 FP8（W8A8）后 batch=1 一步 decode 的权重读取下界是多少？TTFT 会同比例下降吗？

   <details markdown="1"><summary>答案</summary>

   每卡权重 17.6 GB → 8.8 GB，8.8 GB / 3.35 TB/s ≈ 2.6 ms（BF16 是 5.3 ms）。TTFT 不同比例：Prefill 是 compute-bound，受益的是 FP8 GEMM 算力翻倍（1979 vs 989 TFLOPS）而不是带宽；[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的规律是 TTFT 主要受权重量化影响、TPOT 同时受权重与 KV 量化影响。

   </details>

4. 一个请求 TTFT 0.5 s、TPOT 40 ms、输出 200 token：E2E 多少？decode 占比多少？

   <details markdown="1"><summary>答案</summary>

   E2E ≈ 0.5 + 199 × 0.04 ≈ 8.46 s；decode 约 7.96 s，占 94%。与[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)的例子（3658 ms 里 TTFT 占 300 ms，其余 92% 是 decode）同一结论：长输出下 E2E 受 Decode 主导。

   </details>

5. `--goodput ttft:300 tpot:60`，10 s 内完成 10 个请求，其中 3 个只有 TTFT 超阈值、2 个只有 TPOT 超阈值、其余全达标：Requests/s 与 Goodput 各多少？

   <details markdown="1"><summary>答案</summary>

   Requests/s = 10 / 10 = 1.0；Goodput 按请求做"与"判断，只违反一项也不计入，达标 5 个 → 0.5 req/s。vLLM 的 Goodput 是 req/s 口径，只能对 ttft / tpot / e2el 设阈值。

   </details>

6. `max_num_batched_tokens = 4096`、`max_num_seqs = 256`：running 里 100 个 decode 请求，waiting 里一个 6000 token 的新请求。这一步和接下来两步各怎么调？

   <details markdown="1"><summary>答案</summary>

   第一步：100 个 decode 各 1 token 用掉 100，剩 3996 给新请求做第一段 chunked prefill；第二步：100 + 剩余 2004 个 prompt token，prefill 完成；第三步：它进 1 个 decode token，成为 101 个 decode。`max_num_seqs` 远未到，卡住的是 budget。

   </details>

7. 默认 `cudagraph_capture_sizes` 下，13 个请求的纯 decode batch 会 pad 到哪个桶、白算几行？300 个请求呢（`max_num_seqs = 256`）？

   <details markdown="1"><summary>答案</summary>

   桶是 [1, 2, 4] + 8 步进到 256 + 16 步进到 max，max = min(256 × 2, 512) = 512。13 → 16，白算 3 行；300 → 304（256 以上按 16 步进），白算 4 行。超过 512 才走 eager。

   </details>

8. H100 上一步约 300 个 token 是 memory / compute-bound 的分界。batch 48、K = 5 时投机解码的验证还"免费"吗？batch 96、K = 3 呢？

   <details markdown="1"><summary>答案</summary>

   48 × 6 = 288 < 300，接近临界但仍在 memory-bound 区，验证基本免费；96 × 4 = 384 > 300，进入 compute-bound，每步时间随 token 数线性涨，收益被抵消甚至为负（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)里 batch 128、K=3 是 512 token、每步 17 ms）。

   </details>

9. Llama-3-70B TP8，一个 8192 token 的 prompt 做 PD 分离：逻辑 KV 多大？每 rank 多大？八个 rank 共享一条 400 Gb/s 链路与各有独立链路时的理论传输时间各是多少？

   <details markdown="1"><summary>答案</summary>

   8192 × 320 KiB = 2.5 GiB；每 rank 320 MiB。共享一条 50 GB/s 链路：2.5 GiB ≈ 2684 MB / 50 GB/s ≈ 53.7 ms；八路独立：320 MiB ≈ 335 MB / 50 GB/s ≈ 6.7 ms。前者是五步 decode 的时间，后者与一步 decode 同量级——传输必须与计算重叠。

   </details>

10. `max_loras = 16`、`max_lora_rank = 16`、Llama-3-70B TP8 全部线性层挂 LoRA：每卡槽位占多少显存？相当于多少个例子里的请求？实际只加载 3 个 adapter 时占多少？

    <details markdown="1"><summary>答案</summary>

    槽位大小由 `max_loras × max_lora_rank` 决定：8 个 rank-16 是 1.44 GB / 卡，16 个就是约 2.88 GB / 卡；每个请求每卡 KV 约 94 MB（2350 × 40 KB），相当于约 30 个请求。只加载 3 个也占 2.88 GB——静态买断，与实际加载数无关。

    </details>

### B. 跨篇综合（5 题）

1. 线上 TPOT 从 10 ms 跳到 20 ms，TTFT 不变，最近两个改动是把 token budget 调大和开了 EAGLE K=3。用[《线上调优》](/tuning-from-symptoms-to-parameters.html)、[《Scheduler》](/scheduler-batch-and-fairness.html)、[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)判断该先查哪个。

   <details markdown="1"><summary>答案</summary>

   [《线上调优》](/tuning-from-symptoms-to-parameters.html)：TPOT 高而 TTFT 正常 → 问题在 Decode 一步，不在排队。[《Scheduler》](/scheduler-batch-and-fairness.html)：budget 调大让长 prompt 的 prefill 一次进同一个 step，同批 decode 请求这一步等更久——TPOT 抖，但表现为尖峰（ITL P99）而非稳态翻倍。[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)：开投机后每步 token 数变成 batch × 4，若 batch 约 128 就是 512 > 300，验证步进入 compute-bound，每步 17 ms 左右——稳态翻倍更像这个。先看 `SpecDecodingStats` 的按位置接受率与 batch 大小，再看 ITL 分位数判断是否还有 budget 造成的尖峰。

   </details>

2. 所有请求共享一个 2000 token 的 system prompt。用 DP2 × TP4 部署与 TP8 部署，prefix cache 的行为差在哪？若这些请求还各带不同的 LoRA，命中会怎样？

   <details markdown="1"><summary>答案</summary>

   [《KV Cache》](/kv-cache-memory-core.html)：2000 token 里有 31 个写满的 block，第二个请求全部命中、只 prefill 66 个 token。[《Multi-GPU》](/multi-gpu-scaling-strategies.html)：DP 两个副本各自一个 KV 池、prefix cache 互不可见，system prompt 在每个副本各算一次，且每副本 KV 池只有一半；TP8 只算一次、池更大、单请求 decode 更快但每层通信更多。[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)：块哈希的 `extra_keys` 带 adapter 的名字与路径，不同 adapter 的请求即使 token 完全相同也不能复用同一份 KV——命中率按 adapter 数摊薄。

   </details>

3. 在 PD 分离部署里开 EAGLE 投机解码，会碰到[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《PD 分离》](/prefill-decode-disaggregation.html)各自提到的哪些问题？

   <details markdown="1"><summary>答案</summary>

   [《GPU 执行》](/gpu-execution-kernels-and-graphs.html)：D 实例全是纯 decode，`FULL_DECODE_ONLY` 用最少显存拿到 CUDA Graph 收益；但开投机后"纯 decode batch"是每请求 `1 + K` 个 token，预算截断 draft 会让 batch 掉出 FULL 图。《GPU 执行》的投机解码一节还说：EAGLE 的第一个 draft 需要 target 对 prompt 最后一个 token 的 hidden state，而[《PD 分离》](/prefill-decode-disaggregation.html)的 KV Transfer 只传 KV 不传 hidden state——D 要么重算最后一个 token，要么 P 侧多传一段；draft 模型的 TP 与 target 绑定，EAGLE 头一层按 TP8 切后通信占比远高于 target。

   </details>

4. 把 `max_num_seqs` 从 256 调到 512 想提高吞吐。用[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)、[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)、[《KV Cache》](/kv-cache-memory-core.html)、[《线上调优》](/tuning-from-symptoms-to-parameters.html)预判会发生什么、该看什么指标。

   <details markdown="1"><summary>答案</summary>

   先看名额是不是真的用完了，没用完就什么都不会变。用完了，放开以后 running 可以到 512，但 KV 未必装得下。[《KV Cache》](/kv-cache-memory-core.html)：每个请求约 734 MiB，每卡约 92 MiB；每卡约 50 GiB 的池放得下约 550 个，512 个满长请求刚好装下，输出再长一些就会触发抢占和重算。[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)：即使装得下，生成的每一步也要读全部 KV，256 个请求时每卡读 24.6 GB，已超过权重的 17.6 GB；512 个时读 49.3 GB，TPOT 从 15.6 ms 涨到 23 ms，吞吐从 16.4k 涨到 22.3k（+36%）。[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)：TPOT 目标若是 20 ms，这一步就让全部请求越线，Goodput 掉到 0。[《线上调优》](/tuning-from-symptoms-to-parameters.html)：验证看 TPOT 的 P95、`num_preemptions` 的速率、`kv_cache_usage_perc` 和逐请求算的 Goodput，而不是 tokens/s；有 TPOT 目标时，按目标设名额，多出的请求在队列里等，TTFT 变长就加副本。

   </details>

5. 要把一个 MLA 模型跑到一块新芯片上，并做 PD 分离。[《PD 分离》](/prefill-decode-disaggregation.html)、[《模型适配》](/model-adaptation-architecture.html)、[《硬件解耦》](/hardware-abstraction-and-portability.html)各要求你改或检查什么？

   <details markdown="1"><summary>答案</summary>

   [《PD 分离》](/prefill-decode-disaggregation.html)：`compute_tp_mapping()` 对 MLA 的处理是 latent cache 在 TP rank 间复制、选一个源，与 GQA 按 head 切分拼接不同；两侧 block size、dtype、TP 布局必须满足 Connector 兼容性。[《模型适配》](/model-adaptation-architecture.html)：MLA 是状态表示变化，触及运行时层——`KVCacheSpec`（MLA 类型）、块大小换算、专用 MLA attention backend、吸收 / 非吸收两条路径。[《硬件解耦》](/hardware-abstraction-and-portability.html)：新芯片经 `Platform` 子类接入，`get_attn_backend_cls` 要能派发一个支持 MLA 布局的 backend（OOT 可用 `AttentionBackendEnum.CUSTOM` 注册），`check_and_update_config` 在启动时拒绝不支持的配置，调度器代码里不能出现设备判断。

   </details>

### C. 面试题（8 题）

1. 让你从零设计一个 LLM Serving 系统，先要回答哪几个问题？为什么按这个顺序？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先定义 workload：服务对象是持续生成过程，输入 / 输出长度未知，Prefill compute-bound、Decode memory-bound（[《为什么 LLM Serving 难》](/why-llm-serving-is-hard.html)）；(2) 再定尺子：TTFT / TPOT / ITL / Goodput，指标映射到阶段（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）；(3) 画全景：控制面 / 数据面分离，Scheduler 决策、ModelRunner 执行、之间只传元数据（[《vLLM 整体架构》](/vllm-architecture-overview.html)）；(4) 四个核心问题——这一轮谁执行多少（token 级调度）、状态放哪怎么复用（分页 KV + Prefix Cache）、怎么算得更快（四种浪费）、怎么扩出去（TP/PP/EP/CP/DP）；(5) 四个横切约束：输入在变（LoRA、多模态）、输出在变（采样参数、结构化输出）、模型在变、硬件在变，要有分层的适配边界。
   **追问方向**：为什么调度单位是 token；KV Cache 为什么是第一号内存问题；什么时候需要 PD 分离。
   **好答案与一般答案的区别**：一般答案罗列 PagedAttention、continuous batching 等名词；好答案先从 workload 推出约束，再说每个机制解决哪个约束。

   </details>

2. 线上 TTFT 的 P99 突然飙升，TPOT 正常，你的排查顺序是什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先确认口径：TTFT 含排队、首 token 采样、网络，不等于 Prefill；先在 `/metrics` 上把它拆成 `request_queue_time_seconds` 与 `request_prefill_time_seconds`，看谁在涨（[《线上调优》](/tuning-from-symptoms-to-parameters.html)）；(2) 看排队：`num_requests_waiting_by_reason` 的 `capacity` / `deferred`、running 是否到 `max_num_seqs`、`kv_cache_usage_perc` 是否贴近 1、`num_preemptions` 速率（《线上调优》、[《Scheduler》](/scheduler-batch-and-fairness.html)）；(3) 看长 prompt 是否独占 token budget、`long_prefill_token_threshold` 是否合适；(4) 看 Prefix Cache 命中率（`prefix_cache_hits` / `prefix_cache_queries`）是否掉了——是否有人换了 system prompt、改了工具描述或顺序（工具段在 prompt 最前面，[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）、工作集是否超过了块池、是否 DP 副本变多分散了缓存（[《KV Cache》](/kv-cache-memory-core.html)、[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；(5) 多模态：encoder 预算不够会把 `num_new_tokens` 截到图之前、图必须整体编码（《请求形态的扩展》）；结构化输出的 grammar 编译在 TTFT 上（[《输出在变》](/output-changes-sampling-and-structured-output.html)）；(6) PD 分离下还有 Proxy 往返、D 分配等待、握手与传输（[《PD 分离》](/prefill-decode-disaggregation.html)）。
   **追问方向**：TTFT 与 TPOT 同时恶化说明什么；服务端没有 Goodput，如何验证修复；Watermark 与抢占震荡。
   **好答案与一般答案的区别**：一般答案说"加卡或调大 budget"；好答案按"排队 → Prefill → 资源"分段定位，并列出每段的观测量。

   </details>

3. 70B 模型放到 8×H100 上，TP8、DP2 × TP4、TP4 × PP2 各适合什么？你怎么选？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先问装不装得下：70B BF16 约 140 GB，单卡放不下，TP/PP 是被迫拆分，DP 是吞吐倍增器且必须单副本装得下（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；(2) TP8：每卡 17.6 GB 权重、KV 池最大、单请求 decode 最快，代价每层 2 次 all-reduce、每步 160 次，只能在 NVLink 内；(3) DP2 × TP4：两个独立 EngineCore，吞吐随请求数线性、通信减半，但权重两份、每副本 KV 池减半、prefix cache 互不可见；(4) TP4 × PP2：机内只有一台时没必要，PP 用于跨机或 NVLink 不足，且有流水线气泡、需要足够并发；(5) 按 SLO 选：追单请求 TPOT 用 TP8，追高并发吞吐且请求短用 DP；用 Goodput 而非 tokens/s 验证（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）。
   **追问方向**：MoE 模型怎么加 EP（Expert 分到 DP × TP 的所有卡上，不占额外的卡）；超长上下文何时加 CP；如何定位 NCCL 通信问题。
   **好答案与一般答案的区别**：一般答案只说"TP 放机内、PP 跨机"；好答案把 KV 池大小、prefix cache 可见性与通信次数一起放进决策。

   </details>

4. 什么时候该开投机解码？开了之后怎么验证真的赚了？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 原理：用闲置算力换轮次，验证并行化、生成没有，分布严格无损（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)）；(2) 收益条件：batch × (1 + K) 在约 300 token / 步 / 卡的分界之下，验证才"免费"；batch 1、接受长度 2.5 约 2.1×，batch 128 每步慢 1.9 倍、吞吐反降（《GPU 执行》）；(3) 选 proposer：n-gram 零成本、RAG 抄原文接受长度 3.5 可达 3.5×；EAGLE 需要 hidden state、有自己的 KV group 与 PIECEWISE 图；独立 draft 模型的 KV 要算进显存（1B draft 约 target 的 10%）；(4) 调度侧代价：`1 + K` 进预算、`num_lookahead_tokens` 预留、拒绝回滚；(5) 验证：看 `SpecDecodingStats` 的按位置接受率调 K，用 Goodput 与 TPOT 分位数而不是单请求加速比；高并发吞吐优先的场景先实测。
   **追问方向**：与结构化输出叠加时 FSM 如何推进与回滚；开投机为什么禁用自定义 logits processor、`min_p`、`logit_bias`；PD 分离下 draft 放哪一侧。
   **好答案与一般答案的区别**：一般答案说"小模型猜大模型验"；好答案给出临界点的计算与何时负收益。

   </details>

5. PD 分离到底值不值？你怎么设计一个公平的对比实验？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 分离移除的是两种干扰的直接竞争（长 prompt 拖长本步 → ITL 尖峰；长生成占 KV → 新请求进不来），代价是权重 / 容量共享减少、多了交接（[《PD 分离》](/prefill-decode-disaggregation.html)）；(2) 先算交接账：Llama-3-70B 每 token 320 KiB，2050 token 641 MiB，400 Gb/s 共享链路 13.4 ms、八路并行 1.7 ms，与一步 decode 10 ms 比较决定能否重叠；(3) 两个契约："匹配不等于就绪"、"计算结束不等于块可回收"，以及背压在接纳前 / 交接前 / 交接中 / 超时后四处传播；(4) 公平比较至少三套方案：普通共置、调优过的 Chunked Prefill 共置（[《Scheduler》](/scheduler-batch-and-fairness.html)）、PD 分离，固定总 GPU 数与成本；(5) 先验证正确性，再控制负载分布、扫描到达率找 SLO 失效点、报告 Goodput 与分位数（[《如何衡量 LLM Serving》](/how-to-measure-llm-serving.html)）、主动注入故障。
   **追问方向**：P/D 容量配比怎么估（三段稳态不等式）；MLA 与 TP8 → TP2 的布局重组；PD 与共享缓存、offloading 的区别。
   **好答案与一般答案的区别**：一般答案背"长 prompt 适合分离"；好答案给出交接数据量与时间的量级、两个契约，并说明比较时不能把扩充资源的收益归给架构。

   </details>

6. 一个新模型和一块新芯片要接进 vLLM，各要动哪些层？怎么判断适配"做对了"？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 模型按变化性质分三层：结构变化 → 模型层（新文件 + `ModelRegistry`，权重映射 HF 命名）；状态表示变化（MLA、滑窗、SSM）→ 运行时层（`KVCacheSpec`，最贵）；执行方式变化（量化、kernel）→ 算子层（`QuantizationConfig` + `LinearMethodBase` 子类）（[《模型适配》](/model-adaptation-architecture.html)）；(2) 硬件走 `Platform` 子类 + Worker + Attention Backend + communicator + 算子，经 `vllm.platform_plugins` 注册，Attention Backend 由 Platform 派发而非继承（[《硬件解耦》](/hardware-abstraction-and-portability.html)）；(3) OOT 的前提是主仓库有稳定契约，没抽象出来的能力仍要上游补；(4) 判断标准：Serving Core 里没有 `is_cuda()` 一类判断、能力可查询、不支持的配置启动时失败、插件能独立演进、"能跑"之外还要数值 / KV / 多卡通信 / 性能全部验证；(5) 请求路径上 API、Engine、Scheduler、KVCacheManager 都不关心设备。
   **追问方向**：MTP 的暂存 / 提交状态怎么落地；`KVCacheSpec` 如何管滑窗 + full attention 混合模型；能力契约为什么用 Protocol 不用继承树。
   **好答案与一般答案的区别**：一般答案说"写个模型类、写个 kernel"；好答案先问"改了算什么 / 状态长什么样 / 怎么算 / 在哪个设备"，再决定变化停在哪一层。

   </details>

7. 解释 PagedAttention 与 Prefix Cache，以及它们如何反过来影响调度和请求形态。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 问题：请求长度到达时未知，按最坏预留连续显存让有效 KV 只占 20.4%–38.2%（[《KV Cache》](/kv-cache-memory-core.html)）；(2) 分页：固定 `block_size` 的块、用多少申请多少、Block Table 做逻辑到物理映射，碎片上限一块；(3) Prefix Cache：块满才进缓存，链式哈希编码整个前缀，`ref_cnt` 共享物理块，所有 `ref_cnt == 0` 的块在同一条 LRU 队列上、驱逐是分配的副作用；2000 token 的 system prompt 命中 31 个 block；(4) 对调度的影响：抢占选重算不选 swap，因为前缀块大多还在（[《Scheduler》](/scheduler-batch-and-fairness.html)）；Admission 与 Watermark 由块数触发；(5) 对请求形态的影响：LoRA 与多模态要往 `extra_keys` 加 adapter 的名字与路径、图片哈希与偏移， 否则错误复用（[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)）；EAGLE 主动少命中一块以拿 hidden state（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)）；DP 副本间缓存不共享（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；PD 下 P 命中不等于 D 免传（[《PD 分离》](/prefill-decode-disaggregation.html)）。
   **追问方向**：GQA / MLA / FP8 三个正交层面各缩多少；KV 读取何时超过权重读取；分层存储的带宽量级。
   **好答案与一般答案的区别**：一般答案把它讲成"虚拟内存分页"就停下；好答案说清复用粒度是块、`ref_cnt` 与哈希两者独立，并能举出它牵动的三四处系统行为。

   </details>

8. 同一个请求（Llama-3-70B、8×H100、TP=8、2050 + 300 token）在系列里被算了五笔账，各是什么？为什么说没有一个数字能单独说明问题？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 显存账：KV 37 个 block / 734 MiB，其中 system prompt 的 31 个可被后续请求复用（[《KV Cache》](/kv-cache-memory-core.html)），对比每卡 17.6 GB 权重；(2) 调度账：没有 prefill 阶段，chunk = 512 时 2050 token 分 5 段追平（[《Scheduler》](/scheduler-batch-and-fairness.html)）；(3) 时间账：Prefill 92 ms、300 步 decode 3000 ms，decode 占 97%（[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)）；(4) 通信账：TP8 每步 160 次 all-reduce、一共合并 2.5 MiB；数据量很小，时间主要花在启动和等待上（[《Multi-GPU》](/multi-gpu-scaling-strategies.html)）；(5) 交接账：拆成 PD 两池时 641 MB KV 跨节点搬一次，约 13 ms（[《PD 分离》](/prefill-decode-disaggregation.html)）。(6) 优化一笔常动另一笔：大 batch 省时间账但涨显存账、投机解码省轮次但涨每步时间和 KV 预留、PD 分离去掉干扰但加了交接账——合起来才是系统。
   **追问方向**：batch 从 1 到 32 为什么单步时间不是 ×32（7B / A100 口径 ~10 → ~15 ms，权重只读一遍）；哪一笔账会随上下文长度反转（32K 时 KV 读取超过权重）；PD 交接时间与一步 decode 比，什么时候必须与计算重叠。
   **好答案与一般答案的区别**：一般答案只报一个吞吐或延迟数字；好答案能说出每笔账属于哪一层（显存 / 调度 / 执行 / 通信 / 交接）、量级是多少，并举出一个"改善一笔、恶化另一笔"的例子。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出十八篇各讲什么；知道 PagedAttention、Continuous Batching、Chunked Prefill、CUDA Graph、投机解码、TP / PP / EP、PD 分离这些名词 |
| 掌握 | A 组能不翻书算出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个 serving 系统的指标面板能按"排队 → Prefill → Decode → 资源"定位瓶颈，拿到一个部署方案能算出 KV 池、每步时间与通信次数 |
| 能教人 | C 组每题能给出全部要点并预判追问；能解释十八篇里每个反直觉结论为什么成立（调度单位是 token、重算比 swap 好、投机解码高并发下负收益、TP 不减单请求延迟、图片贵在 KV、PD 分离不产生全局调度器） |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 4 题、C 组每题能说出一半以上要点。没过的部分回到第二章对应篇的"必记"，再回该篇正文；[《vLLM 整体架构》](/vllm-architecture-overview.html)的 L0 总图与处理一个请求的时序图、[《Scheduler》](/scheduler-batch-and-fairness.html)的 EngineCoreProc 循环、[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)的翻译层、槽位图与 Worker 循环可以当作源码层面的验收——一个概念若在对象、状态变化和调用链里找不到对应，就还没落地；[《vLLM 与 SGLang》](/vllm-vs-sglang.html)的对照可以当作方法的验收——换一个引擎，还能不能逐层问出同样的问题。

## 六、下一步

十八篇讲的是 memory-bound 的 LLM serving 以及 vLLM 如何组织它，三个方向紧邻但不在范围内：

- **模型作为计算对象的本身**——参数量、Prefill / Decode 的 FLOPs 与访存量、KV Cache 的大小公式、GQA / MLA 对 KV 的影响——是本系列的前置，本系列直接使用这些结论而不再推导，在[《现代 LLM 结构：从 GPT-2 到今天的演进》](/llm-architecture-evolution-roadmap-from-gpt2.html)。
- **图像与视频生成模型的推理**是另一半：单请求就 compute-bound、没有 KV cache、batch 几乎不提吞吐、请求时长可预测，几乎每一个系统答案都相反，在[《多模态与生成模型的推理基础设施：从一张图的编码到一段视频的生成》](/diffusion-model-inference-infrastructure.html)。
- 本系列在 Infra 学习路径里的位置，以及它前后的系列，见[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。

回到总纲：[《大模型推理系统揭秘：从 vLLM 看 LLM Serving Infra 核心技术》](/deep-dive-into-vllm.html)。

[^q0]: 四个核心问题加四个横切约束：这一轮谁执行、执行多少（token 级调度、Chunked Prefill、准入与抢占）；历史状态放哪、怎么复用、何时释放（分页 KV、Prefix Cache、GQA / MLA / FP8）；已经确定要算的 token 怎么算得更快（四种浪费：CUDA Graph、FlashAttention 与融合、量化，以及让 forward 轮数变少、输出分布不变的投机解码）；一张卡不够怎么扩（TP / PP / EP / CP / DP、PD 分离、集群级的状态平面与编排）；输入、输出、模型、硬件在变时变化停在哪一层（请求级：multi-LoRA 与多模态、采样参数与结构化输出；部署级：三层模型适配、五层硬件边界）。再加上能把每个概念落到源码里的对象、状态变化与调用链（[《vLLM 整体架构》](/vllm-architecture-overview.html)的 L0 总图与处理一个请求的时序图，[《Scheduler》](/scheduler-batch-and-fairness.html)、[《GPU 执行》](/gpu-execution-kernels-and-graphs.html)、[《从 token 到响应》](/tokens-to-response-output-parsing.html)各进程里的调用栈，《GPU 执行》 `SchedulerOutput` → GPU 张量的翻译层），以及把同一套框架用到第二个引擎（SGLang）上、分清出发点与时间差。详见[第二章](#二逐篇回顾)。
[^q1]: 贯穿全文的请求：Llama-3-70B 每 token KV 320 KiB（每层 4 KiB）、请求 734 MiB、权重每卡 17.6 GB、拐点 295 FLOP/B、Prefill 算力下界 37 ms（40% MFU 约 92 ms）、Decode 一步带宽下界 5.3 ms、实测约 10 ms；TPOT = (E2E − TTFT) / (N − 1)，Goodput 按请求计、三项"与"；2050 token 按 512 切 5 段；`block_size` 64、一个 block 每卡 2.5 MiB、2000 token 命中 31 个 block；旧系统有效 KV 20.4%–38.2%；MHA → GQA-8 → FP8 是 2.5 MiB → 320 KiB → 160 KiB；capture sizes [1, 2, 4] + 8 步进 + 16 步进、默认 FULL_AND_PIECEWISE；投机解码分界约 300 token / 步 / 卡、batch 1 约 2.1×、batch 128 每步慢 1.9 倍；TP8 每层 2 次 all-reduce、每步 160 次；8 个 rank-16 LoRA 槽位 1.44 GB / 卡；一张图 KV 约 encoder 输出的 20 倍；PD 交接 2050 token 641 MiB、400 Gb/s 共享链路 13.4 ms；单卡口径（Llama-2-7B / A100）下权重读取 13.5 GB ÷ 2.0 TB/s ≈ 6.6 ms，decode 一步 batch 1 8–12 ms、batch 32 10–18 ms，吞吐 100 → 2000 tok/s。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的三段自测：A 组 10 题判断与计算（至少 8 题）、B 组 5 题跨篇综合（至少 4 题）、C 组 8 道面试题（每题说出一半以上要点）；D 组的表给出"读过 / 掌握 / 能教人"三级的表现。详见[第五章](#五通关自测)。
