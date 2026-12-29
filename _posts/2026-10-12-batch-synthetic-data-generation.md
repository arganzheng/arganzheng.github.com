---
layout: post
series: training-data-engineering
title: "训练数据工程（03）：合成数据的批量生成"
subtitle: "Batch Generation of Synthetic Data"
date: 2026-10-12 21:30:00
tags: [Data Pipeline, Synthetic Data, vLLM, Ray Data, Batch Inference, AI, AI-Infra]
catalog: true
---

> 这是大纲草稿：只有引言、核心问题、主线图、章节表与大纲附注，正文等大纲确认后再写。

上一篇留下的高分文档只有 1998 万篇，不够一个 8B 模型多跑几轮。合成数据把「数据」换成了算力：让一个小模型把这些文档改写成问答、教程、表格，生成的 token 数可以和原文一样多。从系统看，这是一次没有延迟目标、只看吞吐的推理任务，规模是几千到上万 GPU 小时：FinePhrase 用 SmolLM2-1.7B 改写 FineWeb，生成 4860 亿 token 用了约 1.47 万 H100 小时。

> **把 CC-MAIN-2024-10 里 Edu ≥ 3 分的 1998 万篇文档用 SmolLM2-1.7B 改写成四种格式，要生成多少 token、多少 H100 小时？32 张卡跑几天，怎样让引擎一直满载？跑到一半坏了，已经生成的不重来，又不重复写出？生成出来的东西怎样筛掉格式坍缩和重复？**

文中的引擎机制以 vLLM v0.36.0 为准，编排以 Ray 2.61.0 的 `ray.data.llm` 为准（它默认装的是 vLLM 0.34.0，差异处会注明）。

## 一、总览

本篇先算账，再从里往外讲：第二章算出这次生成要多少 token、多少 GPU 小时；第三章是一个引擎实例怎样跑满；第四章是几十个引擎实例和前后的 CPU 段怎样编排；第五章讲跑几天坏了怎么办；第六章讲生成之后的过滤；第七章对照另外两种组织方式。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算一次生成的账，再从一个引擎讲到几十个引擎，然后是续跑、过滤与另外两种组织方式
flowchart TB
    C2["<b>一次生成的账（第二章）</b><br/>• 输入、输出 token 数<br/>• 每卡每秒 token 数从哪来<br/>• GPU 小时与天数"]
    subgraph RUN["把卡跑满（第三、四章）"]
        direction TB
        C3["<b>一个引擎实例（第三章）</b><br/>• 小模型用数据并行，不用张量并行<br/>• 并发序列数、prefix caching 共享模板<br/>• 投机解码在满载时的取舍"]
        C4["<b>几十个引擎实例（第四章）</b><br/>• 模板、tokenize 在 CPU，引擎在 GPU<br/>• 每个实例同时处理几个 batch<br/>• 长输出拖住 batch 怎么办"]
        C3 -->|"一张卡满了，再铺到 32 张"| C4
    end
    C5["<b>跑几天坏了怎么办（第五章）</b><br/>• 单行失败继续、Actor 重启<br/>• 按 ID 的作业级 checkpoint<br/>• 至少一次：重复写出的行怎样去掉"]
    C6["<b>生成之后的过滤（第六章）</b><br/>• 格式与长度校验<br/>• 开头雷同的坍缩<br/>• 再过一遍去重与打分"]
    C7["<b>另外两种组织方式（第七章）</b><br/>• 先起推理服务再发请求<br/>• 共享引擎给多轮生成"]
    C2 -->|"账定了，先跑满一个实例"| C3
    C4 -->|"跑几天必然遇到故障"| C5
    C5 -->|"生成完不等于能用"| C6
    C6 -->|"引擎放进流水线之外的做法"| C7
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef run fill:#e3f2fd,stroke:#1565c0;
    classDef ops fill:#fff3e0,stroke:#ef6c00;
    class C2,C7 base;
    class C3,C4 run;
    class C5,C6 ops;
```

**说明**：

- **一次生成的账**：1998 万篇文档的输入 token 数、四种格式的输出 token 数，用公开的每卡吞吐（FinePhrase 在 H100 上约 9200 token/s）算 GPU 小时，并说明这个吞吐依赖的条件（第二章）。
- **一个引擎实例**：1.7B 的模型一张卡放得下，用数据并行铺满；并发序列数和每步 token 预算怎样定；四种格式各共享一段提示模板，prefix caching 省下多少 prefill；投机解码在满载时可能变慢（第三章）。
- **几十个引擎实例**：`ray.data.llm` 的处理器：聊天模板、tokenize 在 CPU 上的 Actor 池，引擎在 GPU 上的 Actor 池；`max_concurrent_batches` 让一个实例同时处理几个 batch，避免一个 batch 里的长输出拖住整批（第四章）。
- **跑几天坏了怎么办**：单行失败继续、引擎 Actor 重启、按 ID 列的作业级 checkpoint；至少一次意味着可能重复写出，下游按 ID 去重（第五章）。
- **生成之后的过滤**：格式与长度校验；FinePhrase 观察到的开头雷同（Qwen3 1.7B 的 1 万条输出里 7619 条以同一个前缀「Problem:」开头）；生成结果再过一遍上一篇的去重与打分（第六章）。
- **另外两种组织方式**：datatrove 与 NeMo Curator 先起推理服务、流水线发 HTTP 请求；多轮或要共享引擎的生成用 Ray Serve（第七章）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 1998 万篇走到哪一步 |
|---|---|---|---|
| 二 | 一次生成的账 | 输入与输出 token 数（四种格式）<br/>每卡吞吐的来源与前提<br/>GPU 小时、32 张卡要几天<br/>与在线服务的区别：没有 TTFT 目标，只看总吞吐 | 算出要生成多少 token、多少 H100 小时 |
| 三 | 一个引擎实例 | 数据并行与张量并行的取舍<br/>`max_num_seqs`、`max_num_batched_tokens`<br/>prefix caching 与提示模板<br/>投机解码在高并发下的代价 | 一张卡上的引擎配置 |
| 四 | 几十个引擎实例 | `vLLMEngineProcessorConfig` 与处理器的各段<br/>`concurrency`、`batch_size`、`max_concurrent_batches`、`max_tasks_in_flight_per_actor`<br/>输出长短不一时的批处理<br/>模型加载：32 个实例同时拉权重 | 32 个引擎实例怎样分到 4 台节点 |
| 五 | 跑几天坏了怎么办 | `should_continue_on_error`<br/>Actor 重启<br/>`CheckpointConfig`：`id_column`、`generated_id_column`<br/>至少一次与下游去重 | 第二天一台节点挂了，哪些文档要重新生成 |
| 六 | 生成之后的过滤 | 格式、长度、截断<br/>开头雷同与模板化<br/>可验证的数据（数学、代码）要执行校验：CPU 沙箱段<br/>再过一遍去重与打分 | 生成结果里留下多少 |
| 七 | 另外两种组织方式 | 方案一：引擎在流水线的 Actor 里（`ray.data.llm`）<br/>方案二：先起推理服务、流水线发请求（datatrove、NeMo Curator、`HttpRequestProcessorConfig`）<br/>方案三：共享引擎（`ServeDeploymentProcessorConfig`）<br/>各自解决什么、不解决什么 | 同一个任务换一种组织方式 |
| 八、九 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 大纲附注（写正文时删除）

### 与已有文章的分工

- **已讲过**：
  - 合成数据的三类做法、成本是推理 FLOPs、分布坍缩与偏好写入两个风险：《预训练数据工程》第五章第 4 节。
  - vLLM 的连续批处理、Scheduler、KV cache、prefix caching、调优参数：vLLM 系列《Scheduler》《KV Cache》《线上调优》；离线入口 `LLM` 在《架构总览》里一句话带过（「离线批量推理……本系列不单独成篇」）。
  - Ray Data 用 `ray.data.llm` 调 vLLM 做离线批量推理：《Kubernetes 上的 Ray》第二章，一句话。
  - 知识蒸馏的序列级蒸馏（教师推理一遍再 SFT）：后训练系列《知识蒸馏》第六章，只有成本估算。
- **本篇接在哪里**：把「离线批量推理」作为一个几千 GPU 小时的作业来讲：怎样跑满、怎样编排、怎样续跑、怎样过滤。引擎机制只引用 vLLM 系列，不重讲。

### 关键资料与版本

- FinePhrase：[arXiv:2604.13977](https://arxiv.org/abs/2604.13977)（COLM 2026）。第 6 节与表 10：SmolLM2-1.7B、100 张 H100、suffix-32 投机解码、约 9200 token/s/GPU、4860 亿 token、约 1.47 万 GPU 小时；附录 C：vLLM 0.8.4、datatrove 0.6.0；附录 E.3：开头雷同的统计。配套[长文](https://huggingfacefw-finephrase.hf.space/)。
- Ray 2.61.0：`doc/source/data/working-with-llms.md`（处理器各段、并发参数、容错与 checkpoint）、`python/ray/llm/_internal/batch/stages/vllm_engine_stage.py`（`max_pending_requests` 默认是引擎容量的 1.1 倍、`batch_size × max_concurrent_batches < max_num_seqs` 时告警）、`python/requirements/llm/llm-requirements.txt`（`vllm[audio]==0.34.0`）。
- vLLM v0.36.0：`docs/serving/offline_inference.md`、`docs/configuration/optimization.md`。
- datatrove v0.11.0 `pipeline/inference/`（服务模式、请求级 checkpoint）；NeMo Curator v1.4.0 `stages/synthetic/nemotron_cc/` 与 `core/serve/`；NeMo DataDesigner v1.2.0。

### 没核实到的

- CC-MAIN-2024-10 的 FineWeb-Edu 子集有多少 token：数据卡只给了文档数与字节数（61.3 GB Parquet）；写正文时用 datasets-server 的 `token_count` 列统计，或按 FineWeb-Edu 全集的平均篇长推算并写明。
- 9200 token/s/GPU 是 vLLM 0.8.4 下的数字，换到 v0.36.0 是否仍成立没有公开数据；正文只作为「公开的一个数」，推算时写明。
- Anyscale 博客「Ray Data LLM 比 vLLM 同步引擎吞吐高约 2 倍」只是厂商数字，正文不作为结论。

### 需要作者定的问题

- vLLM 版本（总纲附注第 2 个问题）。
- 生成模型是否用 SmolLM2-1.7B：它是 FinePhrase 的选择，有公开吞吐可引；换成更新、更大的模型（例如 Qwen3 系列）就没有公开数字可对。建议：沿用 SmolLM2-1.7B。
