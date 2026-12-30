---
layout: post
title: 模型上线与运维：从 checkpoint 到线上版本和账单（总纲）
subtitle: "Model Release and Operations: From a Checkpoint to a Production Version and Its Bill"
tags: [MLOps, vLLM, Observability, FinOps, AI, AI-Infra]
catalog: true
date: 2026-10-15
---

## 内容简介

《模型上线与运维》是一条**支线**，只讲 MLOps / LLMOps 里和计算栈直接相关的部分：训练出来的权重怎样变成引擎能读、查得出错误的一套文件，新版本怎样在已经占满的 GPU 上换上去，换坏了怎样退回来，跑着的 GPU 花了多少钱、有没有白花。它不讲实验跟踪，也不讲流水线工具。

三篇合起来回答一个问题：

> **训练停下来之后，一个 checkpoint 要经过哪些步骤，才变成线上的一个版本？新版本变差了怎样发现，怎样退回去？GPU 每月的账单里，有多少是真正在算的？[^q0]**

普通后端服务的发布，有编译、测试、错误率这几道关。换成大模型，这几道关都会漏：

- 权重文件放错了、对话模板用了旧的，服务照样启动，照样返回 200；
- 新版本回答变差，错误率一点不动；
- GPU 忙着等通信，监控上的「利用率」照样是 100%。

所以三篇在做同一类事：**把看起来正常、实际有问题的地方找出来，换成能查、能比、能算的数**。

| 篇 | 从什么开始 | 交出什么 |
|---|---|---|
| [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html) | 训练存下的分片 checkpoint | 一个通过四级检查、内容不会再变的版本 |
| [《评测与发布》](/model-evaluation-and-release.html) | 登记好的候选版本 | 全部副本换成新版本，或者退回旧版本 |
| [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) | 跑着服务和训练的集群 | 看板、告警、账单，和下个月要改的配置 |

Table: 三篇各自的起点和产出

## 缩写

{% include glossary-table.html series="model-release-and-operations" %}

## 为什么写这个系列

前面的系列各自走到了上线的门口，没有往下走：

- [《分布式 checkpoint：格式、异步保存与重分片》](/distributed-checkpoint-format-async-save-and-resharding.html)讲训练怎样把状态存下来、怎样接着训。存好的 checkpoint 怎样交给推理引擎，它没有讲。
- [《评测：基准、裁判与污染》](/evaluating-llms-benchmarks-judges-and-contamination.html)讲题目集怎样选、分数怎样算才可信。两个版本差 0.8 个点能不能上线、评测占哪几张卡，它没有讲。
- [《模型网关与多租户》](/model-gateway-multi-tenancy-and-quota.html)讲两个版本之间怎样按比例分流。卡已经占满、起不了第二套副本时怎么办，它没有讲。
- [《集群与资源》](/gpu-cluster-and-resources.html)和[《模型服务》](/model-serving-platform.html)的每个机制都有代价：隔离换利用率，排队换碎片，常驻副本换冷启动。这些代价加起来是多少钱，要有一篇统一来算。

另一头，讲 MLOps 的材料多以传统机器学习为例，模型小，副本多起几个就是。换成 70B 的模型，一个副本占 2 到 4 张卡，重新加载一次以分钟计，很多做法要重新算一遍。

## 适合哪些读者

- **训练工程师**：训完的模型要交给别人上线，想知道交出去的目录里该有什么、交之前自己能查什么。
- **负责推理服务的工程师**：接手换版本、灰度、回滚，要在没有空闲卡的条件下做。
- **管 GPU 平台和预算的人**：要对着账单说清每个团队用了多少、闲置在哪里、下个月改哪个参数。

## 系列的整体主线

主线是一个模型版本的一生：先做出来，再换上去，然后一直跑、一直花钱，直到被下一个版本换掉。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：系列主线：一个模型版本从 checkpoint 到上线，再到账单
flowchart TB
    IN["训练存下的 checkpoint"]
    P1["<b>从 checkpoint 到可上线的模型</b><br/>• 合并分片、改名、换模板、量化成 FP8<br/>• 四级检查：文件、装载、输入输出、数值<br/>• 权重、镜像、参数用内容的哈希固定下来"]
    P2["<b>评测与发布</b><br/>• 新旧版本逐题比较，分清噪声和退化<br/>• 卡占满时怎样灰度，和谁比<br/>• 换掉几个副本之后就不能秒级回滚"]
    P3["<b>可观测、成本与 FinOps</b><br/>• 硬件、容器、引擎、请求四层指标<br/>• 分配率、使用率、有效利用率<br/>• 按团队的账单、每百万 token 的成本"]
    IN --> P1
    P1 -->|"带编号的候选版本"| P2
    P2 -->|"占着卡、产生指标"| P3
    P2 -.->|"导出或量化有错，重做"| P1
    P3 -.->|"单副本饱和点、成本，<br/>定下次的副本数"| P2
    classDef n fill:#f5f5f5,stroke:#616161;
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff3e0,stroke:#ef6c00;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class IN n;
    class P1 a;
    class P2 b;
    class P3 c;
```

**说明**：

- [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)：只确认一件事，上线的就是训练出来的那一个。它不回答这个模型好不好。
- [《评测与发布》](/model-evaluation-and-release.html)：回答好不好，再决定换不换、换多少、什么时候停。
- [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)：版本上线之后一直要用的那套数。它的范围比另外两篇大，同一个集群上的训练任务和开发环境也在账里。
- **两条虚线是往回走的路**。评测发现退化，要能分清是训练、导出还是量化带来的，所以《从 checkpoint 到可上线的模型》要留下 BF16 的基线。压测得到的饱和点和成本，决定下一个版本上线前要备几张卡。

有三样东西从头跟到尾：

| 线索 | 《从 checkpoint 到可上线的模型》 | 《评测与发布》 | 《可观测、成本与 FinOps》 |
|---|---|---|---|
| 是谁 | 用内容的哈希作版本编号 | 指标和响应都带上版本 | 每张卡的时间归到 Pod、团队、租户 |
| 和谁比 | 同一份权重先跑两遍 | 旧版本先跑两遍；灰度时和同时重启的旧副本比 | 月初、月末用同一组算式 |
| 提前留下什么 | 标准样本、清单、BF16 基线 | 逐题输出、旧版本的权重 | 硬件指标、分摊用的标签、访问日志 |

Table: 贯穿三篇的三条线索

## 章节结构与分章导读

### 1. 从 checkpoint 到可上线的模型

[《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)跟着一份 checkpoint 走到登记完成：

- 引擎启动时读哪些文件，每个字段管什么；
- 权重怎样合并、改名、拆开，哪些文件是从底座抄来的、要自己换；
- FP8 量化后多出哪两样东西；
- 哪些不匹配会报错，哪些不会，四级检查各查出什么、查不出什么；
- 怎样用内容的哈希固定一个版本，登记哪些字段。

核心问题是：

> **一个团队在 Llama-3.3-70B-Instruct 上做了 SFT，数据里换了新的工具调用模板。第 3000 步的 checkpoint 要量化成 FP8，用 vLLM 上线。它要经过哪几步？服务能启动、能聊天，怎样确认它就是训练出来的那个模型？两周后要回滚到它，凭什么确定拿到的还是同一份？[^q1]**

### 2. 评测与发布

[《评测与发布》](/model-evaluation-and-release.html)接着上一篇的 FP8 版本，把它换到线上：

- 评测当作一次批量推理，要多少卡时，在哪几张卡上跑；
- 同一个模型跑两遍分数也不同，差多少才算退化；
- 回答变长，副本数怎样跟着变；
- 四种灰度方案各占多少卡；
- 灰度时看哪些指标，为什么要加一个对照副本；
- 回滚要多久，换到第几个副本就不能秒级回滚。

核心问题是：

> **线上 16 个副本，每个 2 张 H100，占满 4 台机器。新版本评测低了 0.8 个点，是退化还是噪声？没有空闲的卡，怎样让它先接一小部分流量？新副本的首 token 变慢，是模型的问题还是缓存没热？换到一半发现不对，回滚要多久？[^q2]**

### 3. 可观测、成本与 FinOps

[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)把从硬件到请求的指标串成一条线，再把指标变成账单：

- 四层指标：硬件（DCGM）、容器与 Pod（kube-state-metrics、Kueue）、引擎（`vllm:*` 和训练框架的约定指标）、请求（网关和 Endpoint Picker）；
- 为什么 `DCGM_FI_DEV_GPU_UTIL_RATIO` 不能说明利用率，分配率、使用率、有效利用率三个数怎样算；
- 指标怎样收上来、留多久，标签太多为什么会让账单出错，XID 和 NCCL 日志怎样告警；
- 训练任务看每个 rank 的时间线，推理服务看 TTFT、TPOT 和单副本饱和点；
- 成本按团队、队列、模型、租户分摊，算出每百万 token 的成本；
- 账算清之后回去改配额、切分、扩缩容，再决定要不要买卡。

核心问题是：

> **一个 64 卡集群上月账单 X 元，监控显示平均分配率 85%、平均 `SM_UTIL_RATIO` 35%。这 50 个百分点的差距分别来自哪里：排队等 gang、训练的通信等待、推理的低峰空转，还是开发环境的长期占用？[^q3]**

### 4. 系列总结与通关自测

[《系列总结与通关自测》](/model-release-and-operations-series-recap-and-self-test.html)不讲新内容。它把三篇压成一张表，整理贯穿三篇的几条线和常见误区，再给一套分三段的自测题。各篇末尾的自测检查一篇读懂了没有，这一篇检查三篇能不能连起来用。

### 第一遍怎么读

三篇可以分开读。先找到自己的情况，只读对应的几章：

| 你的情况 | 第一遍读 | 先跳过 |
|---|---|---|
| 模型训完了，要交给别人上线 | [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)第二、四、七、八章 | [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)第三章第 2、3 节：导出工具已经替你做了 |
| 负责换版本和回滚 | [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)第八章<br/>[《评测与发布》](/model-evaluation-and-release.html)第四、六、七、八章 | [《评测与发布》](/model-evaluation-and-release.html)第三章，等要自己搭评测再读 |
| 值班，看监控和告警 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)第二、三、六章<br/>[《评测与发布》](/model-evaluation-and-release.html)第七章 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)第七、八、九章 |
| 管 GPU 预算 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)第三、七、九、十章 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)第四章：指标怎样采集和存放 |
| 没有急事，想看完整的流程 | [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)第二、七章<br/>[《评测与发布》](/model-evaluation-and-release.html)第四、六、八章<br/>[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)第三、十章 | 各篇的命令和配置 |

Table: 按手上的情况选第一遍读什么

第一遍只抓一件事：**每一步里，哪个数看起来正常却可能有问题，换成哪个数才查得出来。**

## 贯穿系列的实践线

三篇的代码都写在正文里，可以拼成一套最小的上线流程：

| 篇 | 做什么 | 要什么硬件 |
|---|---|---|
| [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html) | `check_release_dir.py` 只读文件头，查一个发布目录<br/>`make_manifest.py` 算出版本编号<br/>`score.py`、`compare.py` 比较 logprob | 前两个不要 GPU<br/>比较 70B 的 BF16 要 4 张 H100，可以换小模型练 |
| [《评测与发布》](/model-evaluation-and-release.html) | `vllm run-batch` 跑一轮评测<br/>`paired.py` 逐题比较，算出区间<br/>用 LWS 的 `partition` 只换一个副本 | `paired.py` 不要 GPU<br/>其余要能跑两个副本 |
| [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) | `obs/`：DCGM Exporter、recording rules、告警和看板<br/>`cost/`：`allocate.py` 按标签分摊 GPU 小时 | 有 GPU 节点的 K8s 集群 |

Table: 三篇的练手内容和硬件要求

## 前置要求与说明

### 前置要求

- 知道 vLLM 怎样启动、TTFT 和 TPOT 是什么（[《大模型推理系统揭秘》](/deep-dive-into-vllm.html)）；
- 知道 chat template 怎样把对话拼成 token（[《从 messages 到 token：chat template》](/messages-to-tokens-chat-template.html)）；
- 知道一个推理副本由几个 Pod 组成、怎样扩缩容（[《Serving 平台》](/serving-platforms-kserve-triton-ray-serve-llm-d-dynamo.html)）；
- 读《可观测、成本与 FinOps》之前，知道 Kueue 的队列与配额（[《AI 任务调度》](/ai-job-scheduling-gang-queue-topology.html)）和 MIG、时间片的区别（[《GPU 共享与切分》](/gpu-sharing-and-partitioning-mig-mps-hami.html)）。

### 版本基线

- **《从 checkpoint 到可上线的模型》与《评测与发布》**：vLLM v0.35.0、llm-compressor 0.16.0、Megatron-Bridge v0.8.0、torchtitan v0.5.0、LeaderWorkerSet v1.1.0、KServe v0.21.0、llm-d v1.1.0；
- **《可观测、成本与 FinOps》**：DCGM Exporter 4.10.0、vLLM v0.35.0（只用指标名）、Kueue v0.21.2、OpenCost v1.122.0、llm-d-router v1.1.0、Kubernetes v1.38.0。

### 数字从哪里来

- 目录大小、张量个数取自公开的模型仓库，可以自己核对。
- 吞吐、饱和点、休眠唤醒时间没有合适的公开数据，正文用的是标明「假设」的值，只为演示算法。套用时换成自己压测的结果。
- 两个例子的规模不同：《从 checkpoint 到可上线的模型》和《评测与发布》是 32 张卡上的一个 FP8 服务，每个副本 2 张卡；《可观测、成本与 FinOps》是 64 张卡的混合集群，推理副本是 4 张卡。单副本饱和点等数字不能互相代入。

## 最终目标

读完之后，遇到下面这些情况，知道先查哪里：

| 看到的情况 | 去哪一篇 | 查什么 |
|---|---|---|
| 新模型能聊天，工具调用却总解析不出来 | [《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html) | 模板、结束 token、解析器三者配不配 |
| 量化后输出乱码 | ^^ | `weight_scale` 是否齐全，有没有打开漏装检查 |
| 要回滚，不确定手里是不是当时那份 | ^^ | 清单的哈希和登记记录 |
| 评测分数掉了一点，能不能上 | [《评测与发布》](/model-evaluation-and-release.html) | 翻转的题数和 95% 区间 |
| 新副本的首 token 比旧副本慢 | ^^ | 前缀缓存命中率，和对照副本比 |
| 能不能再多换几个副本 | ^^ | 剩下的旧副本接不接得住全部流量 |
| 监控说利用率很高，吞吐却上不去 | [《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html) | `SM_UTIL_RATIO`，而不是 `GPU_UTIL_RATIO` |
| 钱花在哪个团队，哪些是闲置 | ^^ | 按分配计费的账单和闲置列 |

Table: 从看到的情况到要读的篇

学完应当能做到三件事：

1. **交付**：把一个训练 checkpoint 做成能上线的版本，说得出每一级检查能查什么、查不出什么；
2. **发布**：在没有空闲卡的集群上换掉一个 70B 模型，事先算好最多换几个、回滚要多久；
3. **运营**：把利用率和账单的差距拆到具体原因，每个原因都对应一个能改的配置。

模型上线之后，下一轮训练还需要新的数据。原始语料怎样变成训练能读的样本，由《训练数据工程》系列讲。

[^q0]: **变成版本**：挑出权重、合并分片、改成引擎认的名字，换上训练用的模板，量化，过四级检查，再用内容的哈希固定下来并登记。**发现变差**：离线评测用逐题配对比较，灰度时按版本分开看延迟、输出长度、停止原因和用户重试，并和同时重启的旧版本副本比，因为模型变差时返回的仍是 200。**退回去**：剩下的旧副本接得住全部流量，就切流量，秒级；接不住，就要分批重新加载，以十分钟计。**账单**：用全部卡的 `SM_UTIL_RATIO` 平均值看有多少真正在算，《可观测、成本与 FinOps》的例子是 35%，另外 50 个百分点分配了没有算，15 个没有分配出去。详见[「系列的整体主线」](#系列的整体主线)。

[^q1]: 导出权重（合并分片、改名、拆开融合的 QKV、转成 BF16），换上新模板和结束标记，再量化成 FP8。确认是不是同一个模型，靠四级检查：文件齐全、权重装全、输入输出的 token 一致、同样的 token 上 logprob 接近；数值要先比训练框架和 BF16，再比 BF16 和 FP8。确定两周后还是同一份，靠权重目录、引擎镜像、启动参数三样都用内容的哈希引用。详见[《从 checkpoint 到可上线的模型》](/from-checkpoint-to-servable-model.html)。

[^q2]: 0.8 个点：例子（示意数据）的 2000 题里 74 题变错、58 题变对，95% 区间是 −0.3 到 +1.9 个点，包含 0，分不出来。灰度：先复制流量，再原地换 1 个副本接 1/16 的会话，低峰再成批换。首 token 变慢：先和同时重启的旧版本副本比，两者相近就是缓存没热。回滚：高峰要 14 个副本，最多换 2 个还能秒级切回；换到 8 个时，低峰仍能切回，高峰要分 3 批重新加载，推算 12 到 16 分钟。详见[《评测与发布》](/model-evaluation-and-release.html)。

[^q3]: 一种典型的构成：推理低峰空转约 15 个点，开发环境长期占用约 10，训练的通信与数据等待约 10，排队占位约 5，checkpoint 写入停顿约 3，启动与冷启动约 2；另有约 5 个点是 `SM_UTIL_RATIO` 低估了受显存带宽限制的负载，不是浪费。每个团队的比例不同，但每一项都有能单独测的指标。详见[《可观测、成本与 FinOps》](/ai-platform-observability-cost-and-finops.html)。
