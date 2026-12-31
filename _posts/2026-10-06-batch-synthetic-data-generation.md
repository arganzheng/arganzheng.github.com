---
layout: post
series: training-data-engineering
title: "训练数据工程（03）：合成数据的批量生成"
subtitle: "Batch Generation of Synthetic Data"
tags: [Data Pipeline, Synthetic Data, vLLM, Ray Data, Batch Inference, AI, AI-Infra]
catalog: true
date: 2026-10-06
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、SGLang v1.0.1、Ray 2.61.0、NeMo Curator v1.4.0 等版本发布于本文日期之后。

[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)给 CC-MAIN-2024-10 去重后的 2.76 亿篇文档打了教育价值分，3 分及以上的只有 1998 万篇、约 209 亿 token。合成数据是把这批高分文档用一个小模型改写成别的格式（数学题、问答、表格、教程），让好内容以不同的面貌多出现几次。

从系统看，这是一次没有延迟目标、只看总吞吐的推理作业：几亿个请求，每个请求的输出长短不一，要在几十张卡上连续跑一天以上。本篇按 FinePhrase（Hugging Face 2026 年的改写数据集，用 SmolLM2-1.7B 改写 FineWeb-Edu）的做法算账，再讲怎样让引擎一直满载、坏了怎样接着跑、生成之后怎样过滤。

> **把 1998 万篇文档用 SmolLM2-1.7B 改写成四种格式，要生成多少 token、多少 H100 小时，32 张卡跑多久？[^q0] 一个引擎实例怎样配才满载，瓶颈是序列数上限还是 KV cache？[^q1] 几十个引擎实例由 Ray Data 编排时，一条 2048 token 的长输出怎样不拖住整批？[^q2] 跑到一半坏了，已经生成的不重来，又不重复写出，怎样做到？[^q3] 生成出来的东西怎样筛？[^q4]**

文中的引擎机制以 vLLM v0.35.0 为准，编排以 Ray 2.61.0 的 `ray.data.llm` 为准。Ray 2.61.0 的 `ray[llm]` 钉的是 vLLM 0.34.0（`python/requirements/llm/llm-requirements.txt`），和 v0.35.0 不同的地方会注明。vLLM 的调度器、KV cache、前缀缓存和投机解码在《大模型推理系统揭秘》里讲过，本篇只讲它们在离线批量生成里怎样取值。

## 一、总览

本篇先算账，再从里往外讲：第二章算出这次生成要多少 token、多少 GPU 小时；第三章是一个引擎实例怎样跑满；第四章是几十个引擎实例和前后的 CPU 段怎样编排；第五章讲跑一天多坏了怎么办；第六章讲生成之后的过滤；第七章对照另外两种组织方式。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先算一次生成的账，再从一个引擎讲到几十个引擎，然后是续跑、过滤与另外两种组织方式
flowchart TB
    C2["<b>一次生成的账（第二章）</b><br/>• 输入、输出 token 数<br/>• 每卡每秒 token 数从哪来<br/>• GPU 小时与天数"]
    subgraph RUN["把卡跑满（第三、四章）"]
        direction TB
        C3["<b>一个引擎实例（第三章）</b><br/>• 72 GB 怎样分：KV cache 决定同时约 245 条<br/>• 前缀缓存：模板在前还是文档在前<br/>• 投机解码在满载时的取舍"]
        C4["<b>几十个引擎实例（第四章）</b><br/>• 模板、tokenize 在 CPU，引擎在 GPU<br/>• 一个实例同时处理几个 batch<br/>• 长输出拖住 batch 怎么办"]
        C3 -->|"一张卡满了，再铺到 32 张"| C4
    end
    C5["<b>坏了以后（第五章）</b><br/>• 单行失败、引擎死掉<br/>• 按 id 的作业级 checkpoint<br/>• 写出不重复，挂掉时那批要重新生成"]
    C6["<b>生成之后的过滤（第六章）</b><br/>• 截断、过短、格式不符、开头雷同<br/>• 2000 条真实输出过一遍：留下约 80%<br/>• 再过一遍去重与打分"]
    C7["<b>另外两种组织方式（第七章）</b><br/>• 先起推理服务再发请求<br/>• 共享 Ray Serve 部署"]
    C2 -->|"账定了，先跑满一个实例"| C3
    C4 -->|"跑一天多必然遇到故障"| C5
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

- **一次生成的账**：1998 万篇 × 4 种格式，输出约 288 亿 token，按 FinePhrase 公开的每卡吞吐约 869 H100 小时，32 张卡约 27 小时（[第二章](#二一次生成的账)）。
- **一个引擎实例**：1.7B 的模型一张卡放得下；同时能跑多少条由 KV cache 决定，一张 H100 同时约 245 条；前缀缓存能省多少 prefill 取决于提示里文档和模板谁在前；投机解码在满载时的取舍（[第三章](#三一个引擎实例)）。
- **几十个引擎实例**：`ray.data.llm` 的处理器把聊天模板、tokenize 放在 CPU 段，引擎放在 GPU 的 Actor 池；`max_concurrent_batches` 让一个实例同时处理几个 batch（[第四章](#四几十个引擎实例)）。
- **坏了以后**：单行失败继续、引擎进程死掉后重启 Actor、按 id 的作业级 checkpoint：写 Parquet 不会重复写出，但挂掉时正在写的那批要重新生成（[第五章](#五坏了以后)）。
- **生成之后的过滤**：截断和过短的输出、格式不符、开头雷同的坍缩、再过一遍去重与打分；FinePhrase 的 2000 条真实输出按前三条规则过一遍，留下 1605 条（[第六章](#六生成之后的过滤)）。
- **另外两种组织方式**：先起推理服务、流水线发 HTTP 请求；多个作业共享一个 Ray Serve 部署（[第七章](#七另外两种组织方式)）。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 1998 万篇走到哪一步 |
|---|---|---|---|
| 二 | 一次生成的账 | 输出 token 数（四种格式）<br/>每卡吞吐的来源与前提<br/>GPU 小时、32 张卡要多久 | 算出要生成 288 亿 token、869 H100 小时 |
| 三 | 一个引擎实例 | 数据并行还是张量并行<br/>72 GB 怎样分：KV cache 与同时跑的序列数<br/>前缀缓存：模板在前还是文档在前<br/>投机解码在满载时的取舍 | 一张卡上的引擎配置 |
| 四 | 几十个引擎实例 | 处理器的各段<br/>`concurrency`、`batch_size`、`max_concurrent_batches`<br/>长短不一的输出怎样不拖住 batch | 32 个引擎实例分到 4 台节点 |
| 五 | 坏了以后 | 三种坏法<br/>引擎进程死掉时重启 Actor<br/>`CheckpointConfig` 的两阶段提交 | 第二天一台节点挂了，哪些文档要重新生成 |
| 六 | 生成之后的过滤 | 四条规则<br/>2000 条真实输出过一遍<br/>可验证内容的执行校验 | 生成结果里留下约 80% |
| 七 | 另外两种组织方式 | 引擎在流水线的 Actor 里<br/>先起推理服务、流水线发请求<br/>共享 Ray Serve 部署<br/>其他生成工具落在哪一种 | 同一个任务换一种组织方式 |
| 八 | 动手（建议） | 在一张卡上跑通改写，量出每卡吞吐 | |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、一次生成的账

### 1. 要生成多少 token

#### 1.1 输出：约 288 亿 token

FinePhrase 用四个提示模板，把每篇文档分别改写成数学题（math）、问答（faq）、表格加一个问答（table）、教程（tutorial），每种格式各一条输出。它公布的全量是 13.5 亿条输出、4860 亿个补全 token，平均每条约 360 token。照这个比例算本例：

$$19.98\text{M 篇} \times 4 \text{ 种} \times 360 \text{ token} \approx 288 \text{ 亿 token}$$

#### 1.2 输出长度：中位数两三百，长尾到 2048

四种格式的输出长度不一样。从 FinePhrase 公开数据集里每种格式取 500 条（5 个位置各 100 条）看 `completion_tokens`：

| 格式 | 平均 | 中位数 | P90 | P99 | 到 2048 上限被截断 |
|---|---|---|---|---|---|
| math | 244 | 197 | 507 | 1228 | 2 条 |
| faq | 390 | 380 | 661 | 2048 | 6 条 |
| table | 231 | 179 | 405 | 986 | 4 条 |
| tutorial | 392 | 337 | 687 | 2048 | 5 条 |

Table: FinePhrase 四种格式各 500 条输出的长度（token）

这 2000 条的平均是 314，低于全量的 360，样本小；下面的账仍按全量的 360 算。表里更重要的是形状：中位数两三百，P99 上千，少数一直写到 2048 的上限。这条长尾决定了第四章的批处理怎样安排。

#### 1.3 输入：每条约 1159 token，是输出的 3 倍多

每条请求的输入也不短：系统头 24 token、提示模板 59 到 107 token（SmolLM2 的 tokenizer 实测），加上文档本身。Edu 子集平均每篇约 1045 token（按 Parquet 字节推算），一条请求的输入约 1159 token，**是输出的 3 倍多**。全部 prefill 约 926 亿 token。

### 2. 每卡每秒多少 token

FinePhrase 的论文给了一个数：100 张 H100、SmolLM2-1.7B、suffix-32 投机解码，**约 9200 补全 token/秒/卡**，全量约 1.47 万 H100 小时。这个数有两个前提：

1. **只数补全 token。**9200 是 4860 亿补全 token 除以总 GPU 时间，prefill 的时间已经算在里面；输入更长或更短，这个数都会变。
2. **改写任务对投机解码友好。**改写的输出大段照抄输入，suffix 投机解码从输入里找候选的命中率高（第三章第 4 节）；换成开放式生成，加速会小得多。

> [!NOTE] 9200 是在哪个 vLLM 版本上量的
>
> 论文附录写的是 vLLM v0.8.4、datatrove v0.6.0。datatrove v0.11.0 的 `examples/inference/finephrase.py` 用的是同一套配置（`max_num_seqs=2048`、`max_num_batched_tokens=16384`、`gpu_memory_utilization=0.90`、suffix 32），文件头注释写 suffix 投机解码带来 1.75 倍加速；但 datatrove v0.11.0 要求 vLLM ≥ 0.10.0，9200 到底是在哪个版本上量的，公开材料对不上。换到 v0.35.0 是否仍是这个数，没有公开数据。

### 3. GPU 小时与天数

$$\frac{288 \text{ 亿 token}}{9200 \text{ token/s} \times 3600} \approx 869 \text{ H100 小时}$$

本系列的集群有 4 台 8 卡 H100 节点，32 张卡跑约 27 小时，一天多一点。和前两个作业放在一起：

| 作业 | 资源 | 时间（本系列集群） |
|---|---|---|
| 作业一：抽取、过规则 | 约 5.6 万核·小时 | 约 22 小时 |
| 作业二：打分 | 约 85 H100 小时 | 约 2.7 小时 |
| 合成：四种格式的改写 | 约 869 H100 小时 | 约 27 小时 |

Table: 三个作业的资源对照

合成是打分的 10 倍：打分每篇只要一次前向，改写每个 token 都要一次前向。这也是它和在线推理的区别：没有首 token 延迟的目标，只看 32 张卡一天能写出多少 token，所有配置都朝「让每张卡一直有活」去调。

## 三、一个引擎实例

### 1. 数据并行，不用张量并行

SmolLM2-1.7B 的 bf16 权重约 3.4 GB，一张 80 GB 的 H100 放得下还有大量剩余。这种模型每张卡起一个独立的引擎实例，32 张卡就是 32 个实例，各自处理一部分文档，实例之间不通信。张量并行把一层切到几张卡上，每层都要做一次 all-reduce，只在一张卡放不下权重和 KV cache 时才值得；对小模型只增加通信，不增加吞吐。多卡并行的取舍见[《Multi-GPU：一张卡不够时如何扩展？》](/multi-gpu-scaling-strategies.html)。

### 2. 同时跑多少条：KV cache 说了算

#### 2.1 两个上限：`max_num_seqs` 与 KV cache

引擎每一步把所有在跑的序列合成一个 batch，每条前进一个 token（连续批处理，见[《Scheduler：GPU 这一轮到底给谁用？》](/scheduler-batch-and-fairness.html)）。同时跑的序列越多，每一步读一次权重摊到的 token 越多。上限有两个：

- **`max_num_seqs`**：调度器一步最多放多少条序列。FinePhrase 设 2048。
- **KV cache 放得下多少条**：每条在跑的序列要把它的全部上下文（输入加已生成的部分）存在 KV cache 里。

#### 2.2 每个 token 的 KV：192 KiB

SmolLM2-1.7B 有 24 层、32 个 KV 头（没有用 GQA，KV 头数等于注意力头数）、每头 64 维，bf16 下每个 token 的 KV 是：

$$2 \times 24 \times 32 \times 64 \times 2 \text{ B} = 196{,}608 \text{ B} = 192 \text{ KiB}$$

#### 2.3 72 GB 怎样分：同时约 245 条

按 `gpu_memory_utilization=0.90`，引擎能用 72 GB，减去 3.4 GB 权重、再留 4 GB 给激活和 CUDA graph（假设），KV cache 约 64.6 GB，放得下约 32.8 万个 token。一条在跑的序列平均占「1159 个输入 + 一半的输出 180」≈ 1339 个 token，同时能跑约 **245 条**。KV cache 按块分配，把这几个数画进格子：

![一张 H100 的 80 GB 怎样分给权重、激活和 KV cache，KV cache 放得下几条序列](/img/in-post/batch-synthetic-data-generation-kv-budget.svg)

**说明**：

- **① 整张卡**：72 GB 里 KV cache 占九成，权重只有 3.4 GB。1.7B 的模型放在 80 GB 的卡上，显存几乎都给了 KV cache。
- **② 每个 token**：K、V 各一份，24 层各一份，32 个头各 64 维，bf16 每个数 2 字节，合计 192 KiB。一条 1339 token 的序列就要约 251 MiB。
- **③ 按块分配**：vLLM v0.35.0 按 64 个 token 一块分配 KV cache，一块 12 MiB，64.6 GB 共 5133 块。一条平均的序列占 21 块，最后一块空着 5 个位置；按块算是 244 条，按 token 算是 245 条，差别就在这些没填满的块。
- **2048 条要多少**：2048 × 21 = 43,008 块，是放得下的 8.4 倍。

#### 2.4 2048 不是瓶颈，带宽花在读 KV 上

FinePhrase 的 `max_num_seqs=2048` 不是瓶颈，真正限制并发的是 KV cache；设 2048 的作用是让调度器只受 KV cache 限制。反过来，每个 decode 步要读的数据里，KV 约 65 GB，权重只有 3.4 GB：小模型批量生成时，带宽主要花在读 KV 上，模型本身的大小反而次要。KV cache 的分块和分配见[《KV Cache：LLM Serving 的第一号内存问题》](/kv-cache-memory-core.html)。

### 3. 前缀缓存：模板在前还是文档在前

#### 3.1 FinePhrase 的写法只命中一两块

vLLM 默认打开前缀缓存（prefix caching）：一条请求的开头如果和之前某条请求相同，那段的 KV 直接复用，不再 prefill。v0.35.0 默认按 64 个 token 一块（`CacheConfig.DEFAULT_BLOCK_SIZE`）比较，只有填满的块能命中。前缀缓存的查找与驱逐见[《KV Cache》](/kv-cache-memory-core.html#四prefix-cache命中怎么找谁先被驱逐)。

FinePhrase 的提示是「指令在前、文档在后」（`Rewrite the document ... Document: [[DOCUMENT]]`）。同一种格式的所有请求共享「系统头 + 模板」，但只有 83 到 131 个 token，填满一块或两块；文档部分每篇都不同，无法共享。

#### 3.2 文档在前：一篇文档的四条请求共享前缀

如果把文档放在前面、指令放在后面，同一篇文档的四种格式就共享「系统头 + 文档」：

![同一篇文档的四种改写请求在前缀缓存里命中的 token 数](/img/in-post/batch-synthetic-data-generation-prefix.svg)

图里的系统头、尾和四个模板的长度是用 SmolLM2 的 tokenizer 实测的，文档取 Edu 子集的平均篇长 1045（推算）。按一篇文档的四条请求算，要做 prefill 的 token 从 4313 降到 1561，少 64%。代价有两个：

1. **四条请求要在同一个实例里前后挨着跑**，否则前一条的 KV 块可能已经被驱逐。FinePhrase 是每种格式各跑一个作业（`finephrase.py` 对每个模板调用一次 `generate_data`），改成文档在前，就要把四种格式放进同一个作业，按文档排好顺序。
2. **指令放在文档后面，输出质量可能变**。这一点没有公开的对比，要先在小样本上训练评测。

#### 3.3 能省多少总时间

prefill 在总时间里占多少，也没有公开的分解。按 $$2 \times \text{参数量} \times \text{token 数}$$ 估，926 亿个输入 token 约 $$3.2 \times 10^{20}$$ FLOP，按 50% 利用率（假设）约 178 H100 小时，约占 869 小时的五分之一。所以文档在前最多省下总时间的十分之一多一点，不是数量级的变化。

### 4. 投机解码在满载时的取舍

#### 4.1 suffix 方法怎样猜

投机解码每步先猜几个 token，再用目标模型一次验证，猜对的都收下（原理和各种猜法见[《GPU 执行：如何让每个 Token 算得更快？》](/gpu-execution-kernels-and-graphs.html#七投机解码一步产出多个-token)）。FinePhrase 用的 suffix 方法不跑草稿模型：在本条请求的输入和已生成的部分、以及之前完成的请求输出里查后缀树，找到和当前结尾相同的片段，就把它后面的 token 当作候选。改写任务大段照抄原文，命中率高。

#### 4.2 满载时，多验证的 token 要占算力

在线服务里投机解码主要降低延迟；离线批量生成只看吞吐，要看的是每一步多验证的那些 token 值不值：

- 每条序列每步多验证 32 个 token，验证的算量是不开时的 33 倍。并发低时 GPU 算力有富余，多验证几乎是白送的；并发高到算力吃紧时，猜错的那部分就是浪费，吞吐可能反而下降。
- v0.35.0 的 GPU suffix 方法每步总是提出 `num_speculative_tokens` 个候选（`suffix_decoding_max_spec_factor` 和 `suffix_decoding_min_token_prob` 在 v0.35.0 已标为不再生效），猜的长度不会随命中率自动缩短。
- 本例按 KV cache 同时跑约 245 条，每条每步验证 33 个 token，一步约 8085 个 token，按 $$2 \times 1.7 \times 10^9 \times 8085$$ 约 $$2.7 \times 10^{13}$$ FLOP，H100 满峰值（989 TFLOPS）也要约 28 ms；读 65 GB 的 KV 按 3.35 TB/s 约 19 ms。两个下限里算力的更长，猜错的部分会实打实占掉算力。

#### 4.3 这笔账解释不了 1.75 倍

不开投机时，一步的下限是读 KV 的 19 ms，245 条各出一个 token，上限约 1.29 万 token/s，已经高于开了投机的 9200；而 9200 ÷ 1.75，不开投机只有约 5300 token/s，是这个上限的四成。也就是说，不开投机时每一步的实际时间远长于「读完 KV」，多出来的时间花在哪里，公开材料没有分解：prefill、调度、采样、detokenize 和 GPU 利用率都可能占一份。

所以按峰值算力和带宽只能算出下限，不能预测投机解码在满载时是赚是亏。换模型、换并发、换任务，或者调 `num_speculative_tokens`，都要开、关各跑一遍来量。

## 四、几十个引擎实例

### 1. 处理器的各段

#### 1.1 一个改写作业的写法

`ray.data.llm` 把「数据集里的一行 → 一条生成结果」包装成一个处理器（processor），内部是几个 Ray Data 的段：

```python title="ray.data.llm：math 格式的改写作业"
import ray
from ray.data.llm import vLLMEngineProcessorConfig, build_processor

MATH_PROMPT = "Rewrite the document to create a mathematical word problem ...\n\n" \
              "Document: [[DOCUMENT]]"      # finephrase.py 的 math 模板（节选）

config = vLLMEngineProcessorConfig(
    model_source="HuggingFaceTB/SmolLM2-1.7B-Instruct",
    engine_kwargs=dict(
        max_num_seqs=2048, max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90, max_model_len=8192,
        speculative_config={"method": "suffix", "num_speculative_tokens": 32},
    ),
    concurrency=32,            # 32 个引擎 Actor，每个 1 张卡
    batch_size=256,
    max_concurrent_batches=8,
)
processor = build_processor(
    config,
    preprocess=lambda row: dict(
        id=row["id"],
        messages=[{"role": "user",
                   "content": MATH_PROMPT.replace("[[DOCUMENT]]", row["text"])}],
        sampling_params=dict(max_tokens=2048),
    ),
    postprocess=lambda row: dict(
        id=row["id"], text=row["generated_text"],
        n_tokens=row["num_generated_tokens"]),
)
ds = processor(ray.data.read_parquet("s3://bucket/cc-main-2024-10/edu3/"))
ds.write_parquet("s3://bucket/cc-main-2024-10/synthetic/math/")
```

**说明**：

- **CPU 段**：`preprocess`、聊天模板（`ChatTemplateStage`）、tokenize（`TokenizeStage`）、detokenize 和 `postprocess` 都是 CPU 上的段，和[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第四章的 tokenize 一样，在引擎 Actor 之外单独扩缩，不占引擎 Actor 的那一个核。
- **GPU 段**：`vLLMEngineStage` 是一个 Actor 池，每个 Actor 在自己的进程里起一个 `AsyncLLMEngine`，占一张卡。`concurrency=32` 对引擎段是 1 到 32 个 Actor 的自动扩缩池。
- **采样参数**（`max_tokens`、温度等）按行给，可以每行不同。

#### 1.2 一定要显式写 `max_num_seqs`

Ray 2.61.0 建引擎时调用 `engine_args.create_engine_config()`，不传使用场景（usage context）；vLLM v0.35.0 按使用场景给默认值，H100 上「离线 `LLM` 类」是 1024 条、16384 token，没有使用场景时退回调度器的类默认值 128 条、2048 token（`vllm/engine/arg_utils.py` 的 `_set_default_max_num_seqs_and_batched_tokens_args`）。Ray 源码里的注释说「H100 上是 1024」，对 v0.35.0 不成立。不写的话，引擎同时只跑 128 条，KV cache 只用到一半。Ray 默认装的 vLLM 0.34.0 也一样，类默认值同样是 128 条、2048 token。

### 2. 一个 batch 里的长输出

#### 2.1 一次只交一个 batch，最长的那条说了算

Ray Data 一次交给引擎 Actor 一个 batch（`batch_size` 行）。Actor 里的 UDF 把这一批的每一行都发给引擎，哪一行先生成完就先交出哪一行，但这个 batch 对应的 Ray Data 任务要等最后一行写完才结束。如果一个 Actor 同时只处理一个 batch，batch 里最长的那条就决定了这一批要多久：

![32 条长短不一的输出在 8 个序列槽里的两种排法](/img/in-post/batch-synthetic-data-generation-slots.svg)

图里的 32 个长度是 FinePhrase faq 格式的真实输出，为了画得下，把引擎缩小成 8 个序列槽、每批 8 条。一次只交一个 batch 时，batch 1 里那条 2048 让其余 7 个槽各空等一千多到两千步，4 个 batch 共 4443 步，槽只有 42% 的时间在生成。4 个 batch 同时交给引擎时，空出的槽马上补上别的 batch 的请求，2277 步做完，利用率 81%；那条 2048 仍然占着一个槽，但不再拖住别人。

#### 2.2 `max_concurrent_batches` 与 `max_pending_requests`

`max_concurrent_batches`（默认 8）就是一个引擎 Actor 同时处理几个 batch。Ray 2.61.0 的引擎段在初始化时检查：`batch_size × max_concurrent_batches` 小于引擎的 `max_num_seqs` 时打警告，因为交给引擎的请求还填不满它的序列上限。FinePhrase 的配置下要 256 × 8 = 2048，正好等于 `max_num_seqs`。

送进引擎的请求太多也不好：排队的请求越多，调度器每一步要扫的队列越长。所以 Actor 里还有一个信号量 `max_pending_requests`，默认是 `ceil(1.1 × max_num_seqs)`，`max_num_seqs=2048` 时是 2253 条；超过的请求在 Actor 里等，不进引擎。

### 3. 32 个实例同时加载模型

32 个 Actor 同时启动，各自从 Hugging Face 或对象存储下载 3.4 GB 的权重，再做 CUDA graph 捕获。下载 32 次同一份权重是浪费：把模型先放到每台节点的本地盘或共享存储上，`model_source` 指向本地路径，启动只读本地文件。

## 五、坏了以后

### 1. 三种坏法

跑 27 小时，坏的方式有三种：

| 坏法 | Ray 2.61.0 的处理 | 要配什么 |
|---|---|---|
| 某一行生成失败（输入过长、采样参数非法） | 默认抛异常、整个任务失败；`should_continue_on_error=True` 时这一行带着 `__inference_error__` 列输出，继续跑 | 打开 `should_continue_on_error`，事后把有错误的行挑出来重跑 |
| 引擎进程死掉（`EngineDeadError`），Actor 还活着 | Actor 调用 `os._exit(1)` 自己退出，让 Ray 重启一个新的 Actor（`max_restarts=-1`），任务被重试到健康的 Actor 上 | 不用配；重试的那几个 batch 会从头生成 |
| 整个作业停了（driver 所在节点挂了、要改代码） | 靠作业级 checkpoint 跳过已写出的行 | `CheckpointConfig(id_column="id")` |

Table: 批量生成的三种坏法

### 2. 引擎死掉：Actor 为什么自己退出

Actor 的方法调用绑定在具体的 Actor 实例上，如果只是抛异常，Ray 会把任务重试到同一个 Actor 上，而它的引擎已经死了，重试永远失败。自杀之后 Ray 才会换一个新 Actor。

### 3. 作业级 checkpoint：写出不重复，生成可能重来

作业级 checkpoint 和[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)第八章的作业二一样：每写出一个 block，就把这个 block 里所有行的 id 写成一个 checkpoint 文件；重启时读入任务把已写出的 id 过滤掉。它要求一行进、一行出，并且 id 在读入时就有。所以四种格式要么各跑一个作业（FinePhrase 就是这样），各用文档的 `id`；要么在读入前就把每篇文档展开成四行、带上「id + 格式」的新 id，写成新的输入文件。

写 Parquet 这类文件时，Ray 2.61.0 用两阶段提交（`plan_write_op.py`）：先写一个 pending checkpoint，记下这个 block 将要写出的文件名，再写数据文件，最后把 pending 改名为正式的 checkpoint。挂在中间时，重启后 `checkpoint_filter.py` 找到残留的 pending，删掉与它同名的数据文件，再把这批 id 当作没写过。所以输出里不会有重复的行；代价是这一批要重新生成一遍，挂得越晚，白算的 GPU 时间越多。只有写到 SQL、MongoDB 这类非文件目标时，checkpoint 才在写完数据之后再写，中间挂掉会重复写出，要下游按 id 去重。

> [!NOTE] datatrove 的做法：按单条请求续跑
>
> datatrove 的推理流水线做法不同：每个任务把结果按 `records_per_chunk` 条（默认 6000）切块写出，同时在本地的 SQLite 里记下每条请求的结果；任务重跑时先回放 SQLite 里已有的结果，只给没有结果的请求发新请求。它的粒度是单条请求，比按 block 更细。

## 六、生成之后的过滤

### 1. 四条规则

生成出来不等于能用。FinePhrase 的公开数据和论文给了几类要过滤的东西：

1. **截断。**写到 `max_tokens=2048` 还没停的输出（`finish_reason` 是 `length`），通常是在重复同一段话。上面 2000 条样本里有 17 条，约 0.85%。直接丢掉。
2. **过短或答非所问。**同一批样本里，61 条输出不到 20 个 token，例如只有一句 `Question: Can light accelerate to the speed of light?`，或者「No table / No question-answer pair」。按格式检查：math 要有数字，table 要有 Markdown 表格的分隔行，faq 要有问答对。论文附录 E.3 统计过：SmolLM2 的 math 输出里有 23% 一个数字都没有。
3. **开头雷同（模板坍缩）。**论文附录 E.3 对每个 1B 级模型的 1 万条 math 输出数了前 10 个字符：Qwen3 只有 40 种不同的开头，7619 条都以 `Problem:` 开头；SmolLM2 有 1897 种。论文的结论是，格式越统一，训练出来的模型反而越差（语义多样性与下游分数负相关）。过滤时可以按开头前缀计数，同一前缀超过一定比例就降采样。
4. **再过一遍去重和打分。**同一篇文档的四种改写之间、不同文档改写出的同一道题之间都可能重复。生成结果按[《用 GPU 去重》](/gpu-deduplication-exact-fuzzy-and-semantic.html)的流程再做一遍精确和模糊去重，再用[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)里的 FineWeb-Edu 分类器打一次分，作业形状和前面完全一样。

### 2. 2000 条真实输出过一遍

把第二章那 2000 条 FinePhrase 输出（四种格式各 500 条）按前三条规则依次过一遍。格式检查用的是最粗的写法：math 输出里有没有数字，table 里有没有 `|---|` 这样的分隔行，faq 里有没有问号；tutorial 不查格式。

| 规则 | 去掉 | math | faq | table | tutorial | 剩下 |
|---|---:|---:|---:|---:|---:|---:|
| 截断（`finish_reason` 是 `length`） | 17 | 2 | 6 | 4 | 5 | 1983 |
| 不到 20 token | 61 | 19 | 22 | 11 | 9 | 1922 |
| 格式不符 | 317 | 120 | 56 | 141 | 不查 | 1605 |

Table: FinePhrase 2000 条真实输出按三条规则依次过滤

留下 1605 条，约 80%。去掉最多的是格式不符：单看 math，500 条里 138 条一个数字都没有（28%），和论文附录 E.3 的 23% 是同一个量级。table 的规则偏严，有些输出用竖线排成了表，只是没写分隔行，也被去掉了；正式跑时要先抽样看一遍，再定规则。

被去掉的输出长什么样，各挑一条（原文是英文，节选）：

| 规则 | 格式 | 原文开头 | 生成的输出 |
|---|---|---|---|
| 留下 | math | Previous abstract Next abstract / Session 40 - The Interstellar Medium. … Gamma Ray Burst (GRB) explosions can make kpc-size shells … | `Problem: A kpc-sized shell was observed in the ISM of a spiral galaxy. Estimate the energy released …`，后面是分步解答 |
| 截断 | math | Comparing the Cross-Chain Communication Protocols of EOS, Cosmos, AION, and Wanchain … | 开头是一道题，写到后面变成一行行伪造的日志 `13:59:23 (eos): genesis_block_with_transfer…`，到 2048 token 被截断 |
| 不到 20 token | math | light in space / 1. According to the books, the speed of light in a vacuum is 300,000 km per second … | `Question: Can light accelerate to the speed of light?`，12 个 token，只有题目 |
| 格式不符 | math | Bear Snores On by Karma Wilson … / The Napping House by Audrey Wood … （一份童书书单） | `Create a mathematical word problem based on the numerical data or relationships in the text. Provide a step-by-step solution …`：把指令抄了一遍 |
| 格式不符 | faq | History of geography / The history of geography includes various histories of geography … | `This document provides an overview of the history of geography, from the early thoughts of Herodotus …`：写成了摘要，没有一个问题 |

Table: 过滤前后各一条真实输出（FinePhrase 公开数据，原文与输出均为节选）

留下的 1605 条再数开头：math 剩 359 条，前 10 个字符有 105 种，最多的 `Question: ` 占 101 条（28%）。SmolLM2 的开头比 Qwen3 分散，但同一种开头仍占四分之一以上，第 1 节第 3 条的降采样照样要做。

### 3. 可验证的内容：执行校验

可验证的内容（数学题的答案、代码能不能跑）还可以加一个执行校验段，在 CPU 上的沙箱里算一遍答案。这是又一个 CPU 段，和[《CPU 与 GPU 混合的数据流水线》](/cpu-gpu-data-pipelines-with-ray-data.html)里一样，按吞吐配核数。

## 七、另外两种组织方式

引擎放进流水线的 Actor 里，只是三种组织方式之一：

| 方式 | 引擎在哪里 | 流水线怎样调用 | 适合 |
|---|---|---|---|
| 引擎在流水线的 Actor 里 | `vLLMEngineStage` 的 Actor 里，随作业起停 | 进程内调用 | 一次性的大作业，本篇的情况 |
| 先起推理服务 | 独立的 vLLM 服务（datatrove 的推理流水线为每个任务起一个本地 vLLM 进程；NeMo Curator v1.4.0 的 `InferenceServer` 用 Ray Serve 或 Dynamo 部署） | HTTP 请求（Ray 里对应 `HttpRequestProcessorConfig`） | 引擎要单独调试、扩缩，或流水线不在 Ray 上 |
| 共享 Ray Serve 部署 | 一个长期运行的 Ray Serve 应用 | `ServeDeploymentProcessorConfig` 按部署名调用 | 多个作业或多轮生成共用一组引擎，避免每个作业都加载一次模型 |

Table: 批量生成的三种组织方式

**说明**：

- **引擎在 Actor 里**最省事：模型随作业加载、随作业释放，背压和 checkpoint 都是 Ray Data 的；但每个作业都要重新加载模型，作业之间不能共享引擎。
- **先起推理服务**把引擎和流水线解开：引擎可以先单独压测、调参，流水线只管发请求。代价是多了一层 HTTP 和序列化，背压要自己控制（datatrove 用 `max_concurrent_generations` 限制在途请求数，FinePhrase 设 5000）。
- **共享 Ray Serve 部署**适合多轮生成，例如先生成问题、再生成答案，两轮共用同一组引擎；也适合多个团队的作业排队用同一批卡。

> [!NOTE] 其他生成工具落在哪一种
>
> 专门做合成数据的工具，多数管的是「生成什么、怎样校验」，引擎还是上面三种组织方式之一：
>
> - **NeMo Data Designer 1.2.0**（NVIDIA，PyPI 包名 `data-designer`）：声明每一列怎样生成、怎样校验，通过 OpenAI 兼容的接口连模型端点（NIM、vLLM 服务等），属于「先起推理服务」。
> - **Bespoke Labs Curator 0.1.31**：同一套写法可以接在线 API、vLLM 服务，也可以用 vLLM 在本进程里加载模型（离线模式），后者相当于「引擎在进程里」，但没有 Ray Data 的多机编排。
> - **SGLang 1.0.1 的 `sgl.Engine`**：和 vLLM 的 `LLM` 类对应的离线引擎，不起 HTTP 服务，在本进程里批量生成；要铺到几十张卡，外面仍要一层编排。
>
> 本篇用 `ray.data.llm`，是因为前两篇的作业都在 Ray Data 上，读入、过滤、checkpoint 可以沿用。

## 八、动手（建议）

第 1 至 5 步需要一张 NVIDIA GPU（本系列的配套代码没有在 GPU 上运行过），第 6 步只用 CPU：

1. **准备数据**：从 FineWeb-Edu 取 2000 篇 3 分及以上的文档。
2. **单卡跑 vLLM**：用 `vllm==0.35.0` 的 `LLM` 类、SmolLM2-1.7B-Instruct 和 math 模板生成一遍，记下补全 token 数和用时，算每卡每秒 token 数；分别不开投机解码、开 suffix 32，比较两者。
3. **看并发**：分别设 `max_num_seqs=128` 和 `2048`，看引擎日志里的 KV cache 使用率和同时在跑的序列数，和第三章的 245 条对一对。
4. **换成 `ray.data.llm`**：按第四章的代码在同一张卡上跑，`max_concurrent_batches` 分别取 1 和 8，比较总时间。
5. **试文档在前**：把模板改成「文档在前、指令在后」，四种格式放进同一个作业、按文档排序，看引擎日志里的前缀缓存命中率。
6. **跑一遍过滤**：这一步不要 GPU。从 FinePhrase 公开数据里每种格式取 500 条，按第六章第 2 节的三条规则依次过滤，和那张表对一对，再抽样看被去掉的输出，调整格式规则。

## 九、本文小结

- **先算账。**1998 万篇 × 4 种格式 × 平均 360 token ≈ 288 亿 token；按 FinePhrase 公开的约 9200 token/秒/卡（suffix 投机解码、改写任务）约 869 H100 小时，32 张卡约 27 小时，是打分的 10 倍。
- **输入比输出长。**一条请求约 1159 个输入 token、360 个输出 token，prefill 约占总算量的五分之一（推算）。
- **小模型用数据并行，同时跑多少条由 KV cache 决定。**SmolLM2-1.7B 每 token 的 KV 是 192 KiB，一张卡同时约 245 条；`max_num_seqs=2048` 只是让调度器不先卡住。
- **在 `ray.data.llm` 里显式写 `max_num_seqs`。**不写时 vLLM v0.35.0 退回 128 条。
- **长输出不拖住整批，靠一个引擎同时处理几个 batch。**32 条真实长度的例子里，利用率从 42% 升到 81%；`batch_size × max_concurrent_batches` 要不小于 `max_num_seqs`。
- **三种坏法三种处理。**单行失败继续、引擎死掉换 Actor、作业停了按 id 跳过；写 Parquet 是两阶段提交，输出不重复，挂掉时那一批要重新生成。
- **生成之后要过滤。**截断、过短、格式不符、开头雷同，再过一遍去重与打分。FinePhrase 的 2000 条真实输出按前三条规则过一遍留下 1605 条，去掉最多的是格式不符。

**落地顺序**：

1. 单卡量出每卡吞吐（开、不开投机解码各一次），替换本文的 9200；
2. 用吞吐算出总 GPU 小时，定卡数和时间；
3. 单卡调好 `max_num_seqs`、`max_num_batched_tokens`，看 KV cache 是否用满；
4. 放到 `ray.data.llm` 里，设好 `batch_size × max_concurrent_batches`，打开 `CheckpointConfig` 和 `should_continue_on_error`；
5. 先跑 1% 的数据，做完第六章的过滤，看留下多少、开头分布是否正常，再跑全量。

## 十、自测

1. 本例改写要生成多少补全 token？按 9200 token/秒/卡，32 张卡要多久？
   <details markdown="1"><summary>答案</summary>
   19.98M × 4 × 360 ≈ 288 亿 token；288 亿 ÷ 9200 ÷ 3600 ≈ 869 H100 小时，32 张卡约 27 小时。
   </details>
2. SmolLM2-1.7B 每个 token 的 KV 有多大？为什么它这么大？
   <details markdown="1"><summary>答案</summary>
   2 × 24 层 × 32 个 KV 头 × 64 维 × 2 B = 192 KiB。它没有用 GQA，KV 头数和注意力头数一样多；用 8 个 KV 头的 GQA 时只有四分之一。
   </details>
3. FinePhrase 设 `max_num_seqs=2048`，引擎真的同时跑 2048 条吗？
   <details markdown="1"><summary>答案</summary>
   不会。KV cache 约 64.6 GB、放得下约 32.8 万个 token，每条在跑的序列平均占约 1339 个 token，同时约 245 条。2048 只是让调度器的上限不先起作用。
   </details>
4. 在 `ray.data.llm` 里不写 `max_num_seqs`，H100 上的引擎同时最多跑几条？
   <details markdown="1"><summary>答案</summary>
   128 条（按 vLLM v0.35.0）。Ray 2.61.0 建引擎配置时不传使用场景，vLLM 退回调度器的类默认值 128，而不是离线 `LLM` 类在 H100 上的 1024。
   </details>
5. 把提示改成「文档在前、模板在后」，一篇文档的四条请求 prefill 少算多少？要满足什么条件？
   <details markdown="1"><summary>答案</summary>
   按平均篇长 1045 算，从 4313 个 token 降到 1561 个，少 64%。条件是四条请求在同一个引擎实例里前后挨着跑，否则前一条的 KV 块可能已被驱逐；还要确认指令放在后面不影响输出质量。
   </details>
6. `batch_size=256`、`max_concurrent_batches=1`、`max_num_seqs=2048`，会出什么问题？
   <details markdown="1"><summary>答案</summary>
   引擎同时最多只收到 256 条请求，填不满上限；而且每个 batch 要等最长的那条写完才交下一个，长尾输出让其余槽空等。Ray 2.61.0 会打警告，建议 `max_concurrent_batches` 至少 8。
   </details>
7. 引擎进程死了，为什么 Ray 的引擎 Actor 要自己退出，而不是抛异常？
   <details markdown="1"><summary>答案</summary>
   Actor 的方法调用绑定在具体实例上，抛异常后任务会被重试到同一个 Actor，而它的引擎已经死了，会一直失败。Actor 退出后 Ray 重启一个新 Actor，任务被重试到健康的 Actor 上。
   </details>
8. Qwen3 的 1 万条 math 输出里 7619 条以同一个前缀开头，为什么说这是问题？
   <details markdown="1"><summary>答案</summary>
   格式过于统一，训练数据的多样性下降；FinePhrase 的实验里格式一致性与下游分数负相关，用 SmolLM2（1897 种开头）生成的数据训练出的模型反而更好。
   </details>
9. FinePhrase 的 2000 条输出依次按截断、不到 20 token、格式不符过滤，各去掉多少，剩多少？哪条规则要先抽样再定？
   <details markdown="1"><summary>答案</summary>
   截断 17 条，不到 20 token 61 条，格式不符 317 条，剩 1605 条（约 80%）。格式规则要先抽样：table 按「有没有分隔行」查，会把用竖线排成、只是没写分隔行的表也去掉。
   </details>

[^q0]: 约 288 亿补全 token：19.98M 篇 × 4 种格式 × 平均 360 token（FinePhrase 全量 4860 亿 token ÷ 13.5 亿条）。按 FinePhrase 公开的约 9200 补全 token/秒/卡（100 张 H100、SmolLM2-1.7B、suffix-32 投机解码；论文写 vLLM v0.8.4，datatrove 示例要求 vLLM ≥ 0.10.0，版本对不上）约 869 H100 小时，32 张卡约 27 小时，约 1.1 天。详见[第二章](#二一次生成的账)。
[^q1]: 一张卡一个实例（数据并行）。瓶颈是 KV cache：SmolLM2-1.7B 每 token 的 KV 是 192 KiB，`gpu_memory_utilization=0.90` 时 KV cache 约 64.6 GB（激活留 4 GB 是假设），每条在跑的序列平均约 1339 token，同时约 245 条，远低于 `max_num_seqs=2048`。前缀缓存在 FinePhrase「模板在前」的写法下只省一两个 64 token 的块；文档在前可让一篇文档的四条请求少算 64% 的 prefill。投机解码在满载时赚不赚，按峰值算力和带宽估不出来：FinePhrase 在改写任务上量到 1.75 倍，换任务、换并发要开、关各量一遍。详见[第三章](#三一个引擎实例)。
[^q2]: 让一个引擎 Actor 同时处理几个 batch（`max_concurrent_batches`，默认 8），并保证 `batch_size × max_concurrent_batches` 不小于引擎的 `max_num_seqs`。一个 batch 的任务要等最长那条写完才结束；只处理一个 batch 时其余槽空等，同时处理几个时空槽马上被别的 batch 补上。32 条 FinePhrase 真实长度在 8 个槽里的例子：利用率从 42% 升到 81%。另外要显式写 `max_num_seqs`，Ray 2.61.0 下不写时 vLLM v0.35.0 只给 128。详见[第四章](#四几十个引擎实例)。
[^q3]: 作业停了时，`CheckpointConfig(id_column="id")` 每写出一个 block 记下它的 id，重启时跳过；它要求一行进一行出、id 在读入时就有，所以四种格式各跑一个作业，或事先把每篇展开成四行。写 Parquet 时是两阶段提交：先写 pending checkpoint，再写数据，再改名提交；中间挂掉，重启时删掉没提交的文件，输出不重复，只是那一批要重新生成。单行失败用 `should_continue_on_error` 继续；引擎进程死掉时 Actor 自己退出，Ray 换新 Actor 重试。详见[第五章](#五坏了以后)。
[^q4]: 丢掉写到 `max_tokens` 被截断的（样本里约 0.85%）；按格式检查过短和答非所问的（样本里 3% 不到 20 token，math 里 28% 没有数字）；FinePhrase 的 2000 条真实输出按这三条依次过滤，留下 1605 条；按开头前缀计数，压低模板坍缩（Qwen3 的 1 万条里 7619 条以 `Problem:` 开头）；最后再做一遍精确与模糊去重和质量打分。详见[第六章](#六生成之后的过滤)。
