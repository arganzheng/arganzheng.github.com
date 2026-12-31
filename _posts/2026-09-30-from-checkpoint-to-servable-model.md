---
layout: post
series: model-release-and-operations
title: "模型上线与运维（01）：从 checkpoint 到可上线的模型"
subtitle: "From Checkpoint to Servable Model: Files, Checks and an Immutable Version"
tags: [vLLM, 量化, 模型发布, AI, AI-Infra]
catalog: true
date: 2026-09-30
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、torchtitan v0.5.0 发布于本文日期之后。

训练任务存下的 checkpoint 是给训练自己恢复用的：几十个分片，名字是训练框架的，里面还有优化器状态。推理引擎要的是另一套东西：一组 safetensors，加上 config、tokenizer、chat template、generation config 和量化配置。从前者到后者，**权重只是其中一项；其余几个文件常常从底座模型原样抄来，抄错了服务照样能启动，也照样返回 200**。

> **一个团队在 Llama-3.3-70B-Instruct 上做 SFT，用 Megatron-Bridge 训练，数据里换了新的工具调用模板。第 3000 步的 checkpoint 要量化成 FP8，用 vLLM v0.35.0 上线，每个副本 2 张 H100。这份分片 checkpoint 要经过哪几步，才变成引擎能读的一套文件？[^q0]服务能启动、能聊天，怎样确认它就是训练出来的那个模型？[^q1]两周后要回滚到它，凭什么确定拿到的还是同一份？[^q2]**

## 一、总览

本篇跟着这个 checkpoint 走到它可以上线为止。第二章先看终点：引擎启动时读哪些文件，每个文件管什么。第三到五章做出这些文件，第六章确认选定的引擎版本认得它们，第七章查出那些不报错的错误，第八、九章把结果固定成一个不可变的版本并登记。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一个训练 checkpoint 怎样变成可上线的版本
flowchart TB
    C2["<b>引擎要读的一套文件（第二章）</b><br/>• 权重、config、tokenizer、chat template<br/>• generation config、量化配置<br/>• 每个文件由谁写、引擎哪一步读"]
    subgraph MAKE["做出这套文件（第三至五章）"]
        direction TB
        C3["<b>权重（第三章）</b><br/>• 去掉优化器状态，合并分片<br/>• 改名、拆开融合的张量、定精度<br/>• 写成 safetensors 和索引"]
        C4["<b>权重以外的文件（第四章）</b><br/>• 导出工具写哪些、从底座抄哪些<br/>• SFT 改过的模板、结束标记、新增的 token<br/>• 认新格式的工具调用解析器"]
        C5["<b>量化（第五章）</b><br/>• 在哪一步做，要不要校准数据<br/>• 权重、scale、量化配置三处要一致"]
        C3 -->|"权重已是引擎认得的名字"| C4
        C4 -->|"BF16 的完整目录，留作基线"| C5
    end
    C6["<b>与引擎版本的匹配（第六章）</b><br/>• 架构、量化格式、解析器各看哪个版本<br/>• 升级引擎时哪些要重查"]
    C7["<b>验收：查出不报错的错误（第七章）</b><br/>• 哪一项不匹配会报错，哪一项不会<br/>• 文件、装载、输入输出、数值四级检查<br/>• 每一级用哪里的卡"]
    subgraph FIX["固定下来（第八、九章）"]
        direction TB
        C8["<b>不可变的版本（第八章）</b><br/>• 权重目录、引擎镜像、启动参数一起固定<br/>• 用内容的哈希引用，不用路径和标签"]
        C9["<b>版本登记（第九章）</b><br/>• 从哪一步训练来、用什么验收过<br/>• 状态怎样变，旧版本留多久"]
        C8 -->|"有了唯一的版本号"| C9
    end
    C2 -->|"知道缺哪些文件"| C3
    C5 -->|"FP8 的完整目录"| C6
    C6 -->|"引擎能加载"| C7
    C7 -->|"验收通过"| C8
    C7 -.->|"不通过，回到出错的那一步"| C3
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef make fill:#e3f2fd,stroke:#1565c0;
    classDef gate fill:#fff3e0,stroke:#ef6c00;
    classDef fix fill:#e8f5e9,stroke:#2e7d32;
    class C2 base;
    class C3,C4,C5 make;
    class C6,C7 gate;
    class C8,C9 fix;
```

**说明**：

- **引擎要读的一套文件**（[第二章](#二引擎要读的一套文件)）：先看终点，才知道训练 checkpoint 里缺什么。
- **权重**（[第三章](#三权重从训练分片到-safetensors)）：合并分片、改名、拆开融合的张量，三步都不改数值，却都可能放错位置。
- **权重以外的文件**（[第四章](#四权重以外的文件)）：导出工具大多从底座抄，SFT 改过的部分要自己换上。模型换了一种写工具调用的格式，还要配一个**解析器**（parser）：引擎里的一段代码，从模型写出的文本里找出函数名和参数，填进响应的 `tool_calls` 字段。
- **量化**（[第五章](#五量化fp8-多出来的两样东西)）：FP8 多出 scale 张量和量化配置，三处要一致。
- **与引擎版本的匹配**（[第六章](#六与引擎版本的匹配)）：同一个目录，换一个引擎版本就要重新确认。
- **验收**（[第七章](#七验收查出不报错的错误)）：本篇的重点。前面每一步可能留下的错误，在这里集中查。
- **不可变的版本**（[第八章](#八不可变的版本)）和**版本登记**（[第九章](#九版本登记)）：通过验收的那一份，怎样保证两周后还能原样取回。

### 1. 本文的章节安排

| 章 | 主题 | 内容 | 不报错的错误出在哪里 |
|---|---|---|---|
| 二 | 引擎要读的一套文件 | 六类文件各管什么<br/>vLLM 启动时按什么顺序读<br/>训练 checkpoint 里有而引擎不要的部分 | 同一件事写在两个文件里，例如结束标记 |
| 三 | 权重：从训练分片到 safetensors | 合并分片、改名、拆开融合的张量<br/>torchtitan 与 Megatron-Bridge 两条导出路径<br/>导出精度、LoRA 合并、EMA 权重选哪一份 | 形状相同而名字对错的张量<br/>导出了 EMA 以外的那一份 |
| 四 | 权重以外的文件 | 导出工具写哪些、抄哪些<br/>新模板、结束标记、新增的 token 怎样进到目录里<br/>写一个解析器插件<br/>config 里不影响张量形状的字段 | 沿用底座的旧模板<br/>RoPE 参数不对，只在长文本上变差 |
| 五 | 量化 | FP8 动态量化不需要校准数据，其他格式需要<br/>校准用新模板拼出来的数据<br/>量化后多出来的张量和配置 | 量化配置在，scale 张量却缺了 |
| 六 | 与引擎版本的匹配 | 一份兼容清单：架构、量化格式、tokenizer、解析器<br/>换引擎版本与换权重分开做 | 解析器与新模板的格式对不上<br/>换了实现，数值有小偏差 |
| 七 | 验收：查出不报错的错误 | 不匹配对照表：报错、输出乱码、悄悄变差三类<br/>四级检查：文件齐全、权重装全、输入输出一致、数值接近<br/>每一级要几张卡、从哪来<br/>BF16 和 FP8 分开比，才知道错在哪一步 | 全部集中在这一章查 |
| 八 | 不可变的版本 | 一个版本包含什么：权重目录、引擎镜像、启动参数<br/>Hugging Face 提交号、OCI 摘要、自建清单三种做法<br/>共享的 KV 缓存怎样按版本隔开<br/>怎样从一条响应查到版本 | 路径没变、内容变了<br/>新版本读到旧权重算出的 KV |
| 九 | 版本登记 | 一条完整的登记记录<br/>候选、已评测、线上、可回滚、已退役五个状态<br/>按回滚窗口决定旧版本留多久 | 登记的和线上跑的不是同一份 |
| 十、十一 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、引擎要读的一套文件

### 1. 训练 checkpoint 和发布目录的差别

训练 checkpoint 要能让训练从第 3000 步接着跑，所以除了权重，还存了优化器状态、学习率进度和随机数状态。推理只要权重，却多要几样训练时写在代码和配置里的东西：

| | 训练 checkpoint | 发布目录 |
|---|---|---|
| 用途 | 恢复训练 | 启动推理服务 |
| 权重的名字 | `decoder.layers.0.self_attention.linear_qkv.weight` | `model.layers.0.self_attn.q_proj.weight` 等三个 |
| 权重怎样切 | 按训练的并行方式切成分片 | 完整的张量，按文件大小分装 |
| 优化器状态 | 有 | 没有 |
| 模型结构 | 训练框架的配置 | `config.json` |
| 对话怎样拼成文本 | 数据处理代码里 | chat template 文件 |
| 什么时候停 | 不需要 | `generation_config.json`、tokenizer |
| 大小 | 约 847 GB | BF16 141 GB，FP8 73 GB |

Table: 训练 checkpoint 与发布目录的差别

大小是这样算的：Llama-3.3-70B 有 70 553 706 496 个参数。

- **训练 checkpoint**：按权重和 Adam 的两份动量都用 FP32 保存算，每个参数 12 字节，合计 847 GB。
- **BF16 目录**：每个参数 2 字节，141 GB。
- **FP8 目录**：72.67 GB，第五章逐项算。

训练分片的格式和重分片，[《分布式 checkpoint：格式、异步保存与重分片》](/distributed-checkpoint-format-async-save-and-resharding.html)讲过。本篇从它存好的那份 checkpoint 接着做。

### 2. 每个文件的字段，引擎在哪里用

发布目录沿用 Hugging Face（下文简称 HF）的目录格式。权重存成 [safetensors](# "tip: 一种权重文件格式：开头是一段 JSON 头，写明每个张量的名字、类型、形状和起止位置，后面全是数据字节。读取时不执行代码，也可以只读其中一个张量")，其余是几个 JSON 和一个模板文件。

![发布目录里的文件字段与 vLLM 的用途](/img/in-post/from-checkpoint-to-servable-model-directory.svg)

**说明**：

- 蓝色的几项决定「参数有多少、多大、叫什么」。写错了，名字或形状对不上，多半加载时就报错。
- 橙色的几项决定「同样的权重怎样算、输入怎样拼、什么时候停」。引擎没有第二份资料可以对照，只能照着用。
- 训练后最容易变的，恰好是橙色这几项：换了工具模板、加了结束标记、改了位置编码。

### 3. 同一件事写在两个文件里

有些信息在目录里不止一处，改了一处、漏了另一处，两边就矛盾了：

| 信息 | 写在哪里 | vLLM v0.35.0 怎样用 |
|---|---|---|
| 结束 token | `tokenizer_config.json` 的 `eos_token`<br/>`generation_config.json` 的 `eos_token_id` | 两处合起来，遇到任何一个都停 |
| chat template | `chat_template.jinja`<br/>`tokenizer_config.json` 的 `chat_template` | 先后顺序见[《从 messages 到 token：chat template》](/messages-to-tokens-chat-template.html) |
| 是否量化 | `config.json` 的 `quantization_config`<br/>张量的 dtype 和 `weight_scale` | 按配置建参数，再按名字填 |

Table: 在两个文件里重复出现的信息

以结束 token 为例。Llama-3.3 的 `eos_token` 是 `<|eot_id|>`（128009），`generation_config.json` 里写了三个：128001、128008、128009。128008 是 `<|eom_id|>`，工具调用的消息可以用它结尾。`generation_config.json` 丢了，普通对话照样停得住，以 128008 结尾的工具调用却停不下来。只试普通聊天，发现不了这个错误。

## 三、权重：从训练分片到 safetensors

### 1. 导出的四步

1. **挑出权重**：去掉优化器状态。LoRA 训练要决定把 adapter 合并进权重，还是单独发布；[指数滑动平均](# "tip: exponential moving average，EMA。训练时另外维护一份权重，每步向当前权重靠近一点，相当于对最近若干步取平均")的权重和当前权重是两份，要写明导出哪一份。
2. **合并分片**：把各个 rank 手里的切片按原来的切分维度拼回完整的张量。
3. **改名和拆开**：把训练框架的名字换成 HF 的名字，融合在一起的张量拆成几个。
4. **定精度，写文件**：转成 BF16，分装成若干 safetensors，再写一份索引，记下每个张量在哪个文件里。

名字映射和分片合并的原理，[《权重同步：从训练分片到推理分片》](/weight-sync-from-training-shards-to-inference-shards.html)按张量逐个讲过，那里是训练途中在线传给引擎；这里结果要写成文件。下面只看改名这一步里最难发现的错误。

### 2. 合并分片：按原来切的方向拼

训练时一个权重矩阵按行或者按列切开，分在几个 rank 上。用两个 rank、4 行 4 列的小矩阵看：

![按原来的切分维度合并分片，以及顺序拼反的结果](/img/in-post/from-checkpoint-to-servable-model-shard-merge.svg)

**说明**：

- **方向拼错**：按列切的两份上下拼，得到 (8, 2)，形状不对，加载时会报错。
- **顺序拼反**：形状、名字、dtype 都对，内容全错，引擎照收。
- 分片格式里记着每一块在完整张量里的起始位置，合并工具靠它排顺序。自己写合并脚本时，要读这个位置，不能按文件名排：`rank_10` 会排在 `rank_2` 前面。

### 3. 融合的 QKV 怎样拆

Megatron 把每层的 Q、K、V 三个投影存成一个 `linear_qkv.weight`，HF 目录里是三个张量。Llama-3.3-70B 有 64 个 Q 头、8 组 K/V，每 8 个 Q 头共用一组 K 和 V，所以 Megatron 按组交错存放：8 个 Q 头、1 个 K 头、1 个 V 头，接着是下一组。

下图缩小成 4 个 Q 头、2 组，每个头只画一行三列：

![融合的 QKV 按组拆开与直接按行切的对比](/img/in-post/from-checkpoint-to-servable-model-qkv-split.svg)

**说明**：

- 正确的做法是按组取：每组的前 2 行归 Q，第 3 行归 K，第 4 行归 V。
- 右边把整块按 4、2、2 行直接切开，得到的三个张量**名字、形状、dtype 全对**，内容却错了 5 行。
- 引擎只核对名字和形状，两份它都收。Q 头混进了 K、V 的权重，输出基本是乱码。

写成代码，就是先按头切开，再按编号挑。下面是 Megatron-Bridge v0.8.0 里 `split_qkv_weights` 的主要步骤：

```python title="按组拆开 QKV（节选自 Megatron-Bridge v0.8.0 的 param_mapping.py，略去门控分支）"
heads_per_group = head_num // num_query_groups      # 64 // 8 = 8
qkv_total_dim = head_num + 2 * num_query_groups     # 64 + 16 = 80 个头
total_heads_per_group = heads_per_group + 2         # 每组 10 个头
qkv_reshaped = qkv.view(qkv_total_dim, head_size, hidden_size)  # (80, 128, 8192)

q_slice = torch.cat([                               # 0..7, 10..17, 20..27, …
    torch.arange(
        total_heads_per_group * i,
        total_heads_per_group * i + heads_per_group,
    )
    for i in range(num_query_groups)
])
k_slice = torch.arange(                             # 8, 18, 28, …
    total_heads_per_group - 2, qkv_total_dim, total_heads_per_group
)
v_slice = torch.arange(                             # 9, 19, 29, …
    total_heads_per_group - 1, qkv_total_dim, total_heads_per_group
)
```

> [!NOTE] 同类的错误：Q、K 的行顺序
> 旋转位置编码把一个头的 128 维两两配对。torchtitan 按相邻两维配对，HF 按前一半和后一半配对，所以 torchtitan v0.5.0 导出时要用 `_permute` 重排 Q 和 K 的行。漏了这一步，形状同样不变。

### 4. 两个导出工具各写了什么

| | torchtitan v0.5.0 `convert_to_hf.py` | Megatron-Bridge v0.8.0 `convert.sh export` |
|---|---|---|
| 权重和索引 | 写 | 写 |
| 精度 | 默认 FP32，BF16 要加 `--export_dtype bfloat16` | GPU 后端可用 `--export-weight-dtype` 指定 |
| config、tokenizer、模板 | 不写 | 写，内容来自 `--hf-model` 指的模型 |
| LoRA | — | 默认合并进权重 |
| EMA 权重 | 用另一个脚本 `convert_ema_to_hf.py` | — |

Table: 两个导出工具的输出

例子用的是 Megatron-Bridge：

> [!NOTE] Megatron-Bridge 的仓库搬了家
> 它的独立仓库在 2026 年 12 月 21 日转为只读，代码并进了 Megatron-LM 的 `main` 分支。带着它的 Megatron-LM 正式版还没有发布，所以本文用独立仓库的最后一个正式版 v0.8.0。

```bash title="把第 3000 步导出成 HF 目录"
./scripts/conversion/convert.sh export \
  --executor local --device cpu \
  --hf-model meta-llama/Llama-3.3-70B-Instruct \
  --megatron-path /ckpt/sft-tool-v7/iter_0003000 \
  --hf-path /release/sft-tool-v7-3000-bf16
```

`--hf-model` 有两个作用：提供名字映射的依据，也提供权重以外的文件。这里指的是底座模型，所以导出来的 tokenizer 和模板都是底座的，没有 SFT 换上的新工具模板。

> [!WARNING] 精度参数写漏了，目录会大一倍
> torchtitan 的 `--export_dtype` 默认是 float32。70B 的目录会从 141 GB 变成 282 GB，下载和加载都要多花一倍时间，输出却看不出区别。

## 四、权重以外的文件

### 1. Megatron-Bridge 从底座抄哪些

`save_hf_pretrained` 先写配置类文件，再写权重。对 tokenizer，它会先判断内容有没有改过：

- **没改过**：直接复制底座目录里的原文件，一个字节都不变。
- **改过**：用内存里的那份重新保存。
- `config.json` 来自底座，但会删掉 `quantization_config`，因为导出的权重没有量化。

对大多数训练，这样做是对的。例子里的 SFT 却改了三样训练框架不知道的东西：工具调用的模板、结束标记，可能还有新增的 token。下面三节分别处理。

### 2. 换上训练用的模板和结束标记

新模板写在数据处理代码里，导出工具拿不到。导出之后要补一步，把训练真正用过的模板放进目录：

```bash title="换上训练用的模板"
cp /train/sft-tool-v7/chat_template.jinja /release/sft-tool-v7-3000-bf16/chat_template.jinja
shasum -a 256 /release/sft-tool-v7-3000-bf16/chat_template.jinja
```

`tokenizer_config.json` 里如果还留着旧的 `chat_template` 字段，一起删掉，免得不同的工具读到不同的模板。

如果模板用了新的结束标记，还要改两处：`tokenizer_config.json` 的 `eos_token`，和 `generation_config.json` 的 `eos_token_id`。

### 3. 新增了特殊 token，四处要一起变

模板里的标记可以是普通文本，也可以做成一个特殊 token。做成新 token，词表就多了一个编号，模型里每个编号对应一行权重：

![新增一个特殊 token 时一起变的几处（数值为示意）](/img/in-post/from-checkpoint-to-servable-model-added-token.svg)

少改一处，出错的样子不同：

| 漏了什么 | vLLM v0.35.0 的反应 |
|---|---|
| `vocab_size` 没改，两个矩阵多了一行 | 加载时断言失败：行数必须等于 `vocab_size` |
| tokenizer 有新 token，矩阵和 `vocab_size` 都没扩 | 启动正常；请求里一出现它，就返回 `Token id 128256 is out of vocabulary` |
| tokenizer 还是底座的 | 不报错，新标记被切成几个普通 token，和训练时不一样 |

Table: 新增 token 时漏改一处的后果

**尽量不要新增**。Llama-3.3 的词表里预留了两百多个没有用过的编号（`<|reserved_special_token_…|>`），拿一个来用，矩阵的行数和 `vocab_size` 都不变，只要改 tokenizer 里它的名字。例子的 SFT 用普通文本作标记，没有新增 token。

### 4. 写一个认得新格式的解析器

模型按模板教的格式写工具调用。例子的新模板教它这样写：

```text title="模型的输出"
我来查一下。<call name="get_weather">{"city": "北京"}</call>
```

客户端要的却是 OpenAI 格式的字段：

```json title="响应里应当有的字段"
{"content": "我来查一下。",
 "tool_calls": [{"type": "function",
   "function": {"name": "get_weather", "arguments": "{\"city\": \"北京\"}"}}]}
```

从上面到下面这一步由解析器来做。vLLM 自带几十种，先查有没有现成的：新格式如果和 Hermes 一样是 `<tool_call>{…}</tool_call>`，用 `--tool-call-parser hermes` 就行。都对不上，再写一个插件，放进发布目录：

```python title="sft_tool_v7.py：工具调用解析器插件"
import re

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall, DeltaMessage, DeltaToolCall,
    ExtractedToolCallInformation, FunctionCall, ToolCall,
)
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager
from vllm.tool_parsers.utils import partial_tag_overlap

# !ref p-format +1
CALL = re.compile(r'<call name="([^"]+)">(.*?)</call>', re.DOTALL)

# !ref p-register +2
@ToolParserManager.register_module("sft_tool_v7")
class SftToolV7Parser(ToolParser):
    def __init__(self, tokenizer, tools=None):
        super().__init__(tokenizer, tools)
        self.text_sent = 0          # 正文已经发出多少个字符
        self.calls_sent = 0         # 已经发出几个调用

    # !ref p-full +6
    def extract_tool_calls(self, model_output, request):
        calls = [ToolCall(function=FunctionCall(name=n, arguments=a.strip()))
                 for n, a in CALL.findall(model_output)]
        text = model_output.partition("<call ")[0] if calls else model_output
        return ExtractedToolCallInformation(
            tools_called=bool(calls), tool_calls=calls, content=text or None)

    # !ref p-stream +16
    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text,
                                     previous_token_ids, current_token_ids,
                                     delta_token_ids, request):
        head, tag, _ = current_text.partition("<call ")
        end = len(head) if tag else len(head) - partial_tag_overlap(head, "<call ")
        content = head[self.text_sent:end]
        self.text_sent = max(self.text_sent, end)
        calls = CALL.findall(current_text)
        new = [DeltaToolCall(index=i, id=make_tool_call_id(), type="function",
                             function=DeltaFunctionCall(name=n, arguments=a.strip()))
               for i, (n, a) in enumerate(calls) if i >= self.calls_sent]
        self.calls_sent = len(calls)
        if not content and not new:
            return None
        return DeltaMessage(content=content or None, tool_calls=new)
```

**说明**：

- [格式](#p-format)：和模板里教的写法一字不差。改了模板，这一行也要跟着改。
- [注册名字](#p-register)：启动参数 `--tool-call-parser` 用的就是它。
- [非流式](#p-full)：拿到完整的文本，一次找出所有调用。
- [流式](#p-stream)：文本一段一段地来。`<call ` 可能只到了一半，所以末尾像是标记开头的几个字符先扣住不发；一个调用等 `</call>` 到齐了再整个发出。

> [!NOTE] 这个插件省略了什么
> - 参数不是边生成边发，参数很长时客户端要多等一会儿。
> - 正文恰好以 `<c` 这样的半截标记结束时，扣住的字符不会补发。
> - 解析的逻辑用替身模块试过（一次给全、每次给 1、3、7 个字符，结果相同），没有在 vLLM 里跑过。上线前要过第七章的第三级检查。

解析器在引擎里的位置，以及怎样保证参数符合 schema，见[《从 token 到响应：输出解析》](/tokens-to-response-output-parsing.html)。

### 5. 只影响计算、不影响形状的字段

`config.json` 里的 `hidden_size`、`num_hidden_layers` 写错，参数形状就变了，加载时会报错。`rope_theta` 和 `rope_scaling` 不一样：它们只进入位置编码的公式，任何张量的形状都不变。

[旋转位置编码](# "tip: rotary position embedding，RoPE。按位置把 Q、K 的每一对数旋转一个角度，两个 token 的注意力分数只和它们的角度差有关")给每一对数一个频率 $$f_i$$。相距 $$L$$ 个 token 的两个位置，角度差是 $$L \cdot f_i$$。Llama-3.3 的 `rope_scaling` 把其中的低频降到 1/8，用来支持长上下文。

假设导出时丢了 `rope_scaling`，引擎就用没有降过的频率。两种算法的角度差了多少，可以直接算：

$$\Delta_i(L) = L \cdot \lvert f_i - f_i' \rvert$$

其中 $$f_i'$$ 是按 `rope_scaling` 调整后的频率。每个头 128 维，有 64 个频率，其中 35 个会被调整。代入 `rope_theta` = 500000、`factor` = 8：

| 两个 token 的距离 | 最大的角度偏差（弧度） | 偏差超过 1 弧度的频率 |
|---:|---:|---:|
| 100 | 0.09 | 0 / 64 |
| 1000 | 0.89 | 0 / 64 |
| 8000 | 7.1 | 15 / 64 |
| 32000 | 28 | 21 / 64 |

Table: 丢了 rope_scaling 之后，角度偏差随距离的变化（按公式计算）

相距 100 个 token 时，角度几乎没变，短对话读起来一切正常。相距 8000 个 token 时，15 个频率已经偏了 1 弧度以上，远处的内容就对不准了。所以这类错误**要用长文本查**，只问一句「你好」查不出来。更便宜的办法是在启动之前，把 `config.json` 和底座的逐个字段比一遍，第七章的检查脚本会做。

### 6. 默认采样参数

`generation_config.json` 里还有 `temperature` 和 `top_p`。vLLM 默认读它（`--generation-config auto`），请求里没写的参数就用这里的值。公开的 Llama-3.3-70B FP8 仓库写的是 temperature 0.6、top_p 0.9。

这个文件缺了，默认温度就变成 1.0：同一个请求，回答变得更发散，代码和权重都没有动过。发布时要么保留这个文件，要么在启动参数里用 `--override-generation-config` 写明，并记进版本登记。

## 五、量化：FP8 多出来的两样东西

### 1. 在流程的哪一步做

先导出 BF16 的完整目录，检查通过，再从它量化出 FP8 目录。BF16 目录留着作基线：FP8 的结果不对时，拿 BF16 比一下，就知道错在导出还是量化。

例子用 FP8 动态量化：

- **权重**：每个输出通道（矩阵的一行）一个 scale，量化时算好，写进文件。
- **激活**：每个 token 一个 scale，推理时现算，文件里没有。

因此它**不需要校准数据**。INT8、INT4 等格式常要拿一批样本跑模型，根据激活的范围定 scale；这批样本必须用新模板拼出来，否则统计的是另一种输入。各种格式怎样选，见[《低比特线性层算子》](/low-bit-linear-layer-operators.html)和[《训练后量化：GPTQ、AWQ 与旋转》](/post-training-quantization-gptq-awq-and-rotation.html)。

### 2. 权重和 scale 必须成对

一行权重 $$w$$ 对应一个 scale $$s$$。文件里存的是舍入后的 $$q$$，用的时候再乘回来：

$$q = \mathrm{round}_{\mathrm{FP8}}(w / s), \qquad \hat w = q \cdot s$$

下图是公开仓库 `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` 里真实的一行：

![真实仓库里一行权重的 BF16 值、FP8 值与 scale](/img/in-post/from-checkpoint-to-servable-model-fp8-scale.svg)

**说明**：

- 看第 0 列：1.297e-4 除以 20.294e-4 得 0.0639，最近的 FP8 数是 0.0625，乘回来是 1.268e-4，差 2%。
- 第 8118 列是这一行绝对值最大的数。这个仓库按均方误差选 scale，比「最大值 ÷ 448」略小，所以最大的数被截到 448（FP8 能表示的最大值），乘回来从 0.9297 变成 0.9092。
- 最后一行是 scale 缺失的情形。vLLM 建参数时把 scale 填成 float32 的最小值 −3.4e38，等着被文件里的值覆盖；没有覆盖，乘出来的数就大到没有意义。

### 3. FP8 目录为什么是 72.67 GB

FP8 仓库的配置里写了 `ignore: ["lm_head"]`，量化对象又只有线性层，所以 embedding、`lm_head` 和归一化层仍是 BF16：

| 部分 | 个数 | 每个字节数 | 大小（字节） |
|---|---:|---:|---:|
| 80 层里的线性层权重 | 68 451 041 280 | 1 | 68 451 041 280 |
| embedding、`lm_head`、归一化层 | 2 102 665 216 | 2 | 4 205 330 432 |
| `weight_scale` | 6 717 440 | 2 | 13 434 880 |
| **合计** | | | **72 669 806 592** |

Table: FP8 目录的大小

合计和仓库索引里的 `total_size` 一个字节都不差。张量个数也能这样核对：BF16 目录 723 个，80 层每层多 7 个 `weight_scale`，FP8 目录应当是 723 + 560 = 1283 个。

### 4. 用 llm-compressor 量化

```python title="FP8 动态量化（依照 llm-compressor 0.16.0 的 w8a8_fp8 示例）"
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.utils import load_context
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC = "/release/sft-tool-v7-3000-bf16"
DST = "/release/sft-tool-v7-3000-fp8"

with load_context():
    model = AutoModelForCausalLM.from_pretrained(SRC)
    tokenizer = AutoTokenizer.from_pretrained(SRC)

recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])
oneshot(model=model, recipe=recipe)

model.save_pretrained(DST)
tokenizer.save_pretrained(DST)
```

> [!WARNING] 模板要在量化之前放进源目录
> 把 tokenizer 交给 `oneshot` 时，llm-compressor 0.16.0 会改写它的 `save_pretrained`：保存之后，用**源目录里的原文件**再覆盖一遍，内存里改过的模板会被丢掉，只留一行日志。它这样做是为了去掉校准过程中留下的截断、填充设置。所以不要在脚本里给 `tokenizer.chat_template` 赋值，先把模板文件放进 BF16 目录，两种保存方式的结果才一样。解析器插件不归它管，量化之后要自己复制到 FP8 目录。

## 六、与引擎版本的匹配

### 1. 兼容清单

目录做好了，还要确认选定的引擎版本认得它。每一项看的地方不同：

| 要确认的 | 看哪里 | 不匹配时 |
|---|---|---|
| 架构 | `config.json` 的 `architectures` 是否在 vLLM 的模型注册表里 | 启动报错 |
| 量化格式 | `quantization_config` 的 `quant_method`、`format`，以及引擎自带的 compressed-tensors 版本 | 多数启动报错 |
| tokenizer | 引擎镜像里的 transformers 版本能不能读这份文件 | 启动报错，或个别特殊 token 切法不同 |
| 工具调用解析器 | `--tool-call-parser` 认的格式和新模板教模型写的格式是否一样 | 不报错，`tool_calls` 为空，内容留在正文里 |
| 推理内容解析器 | `--reasoning-parser` 认的标记 | 不报错，思考过程混进正文 |
| 数值 | attention 后端、FP8 kernel 换了实现 | 不报错，logprob 有小偏差 |

Table: 发布目录与引擎版本的兼容清单

例子里要特别确认解析器。SFT 换了工具模板，模型输出的调用格式跟着变了，沿用底座的 `--tool-call-parser` 就解析不出来，要换成第四章写的那一个。插件直接引用 vLLM 内部的模块，升级引擎时这些模块可能改名，所以每次升级都要重跑第三级检查。

### 2. 换引擎和换权重分开做

引擎升级和换权重挤在同一次发布里，出了问题就分不清是谁引起的。分成两次：

1. 权重不变，只升级引擎，拿旧版本自己的输出对比。
2. 引擎不变，只换权重。

第 1 步也要重跑第七章的检查。换了 kernel 的实现，浮点加法的顺序可能不同，结果会有小偏差。原因见[《数值契约与训推一致性》](/numerical-contracts-and-train-inference-consistency.html)。

如果引擎版本是新的，而检查点格式只有它认得，就先升级引擎，稳定几天后再换权重。

## 七、验收：查出不报错的错误

### 1. 不匹配对照表

前面几章可能留下的错误，按出错时的表现分三类。最后一列是下面四级检查里，最早哪一级能查出来。

| 表现 | 哪一项不匹配 | vLLM v0.35.0 的反应 | 哪一级查出 |
|---|---|---|---|
| 启动报错 | 张量名不认识 | `There is no module or parameter named …` | 二 |
| ^^ | 没有量化的模型少了张量 | `Following weights were not initialized from checkpoint` | 一 |
| ^^ | 形状不同、架构不支持、词表行数和 `vocab_size` 不等 | 报错退出 | 二 |
| 输出乱码 | **量化模型**少了 `weight_scale` | 默认不检查，照常启动 | 一 |
| ^^ | QKV 拆错、Q/K 行没有重排 | 名字和形状都对，照常启动 | 四 |
| 悄悄变差 | 模板是底座的旧模板 | 照常拼成文本 | 一 |
| ^^ | 结束 token 少了一个 | 部分回答停不下来，直到长度上限 | 三 |
| ^^ | 解析器和模板对不上 | `tool_calls` 为空，仍返回 200 | 三 |
| ^^ | 默认采样参数变了 | 照常采样 | 三 |
| ^^ | `rope_theta`、`rope_scaling` 不对 | 照常计算，长文本变差 | 一 |
| ^^ | 导出了另一步、另一份（EMA）权重 | 完全正常的一个模型，只是不是这一个 | 四 |

Table: 不匹配对照表

「输出乱码」和「长文本变差」是按计算方式推断的，没有在 70B 上实际制造这些错误来跑。加载时查不查，读的是 vLLM v0.35.0 的 `model_loader/default_loader.py` 和 `models/utils.py`。

四级检查从便宜到贵，前一级不过就不往下跑：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：验收的四级检查，每一级要什么资源、拦住什么
flowchart TB
    L1["<b>一、文件</b><br/>• 只读文件头，不要 GPU，几秒<br/>• 拦住：缺张量、缺 scale、模板不对、config 丢字段"]
    L2["<b>二、装载</b><br/>• 用上线的镜像和参数启动一个副本<br/>• 拦住：名字、形状、架构、漏装的张量"]
    L3["<b>三、输入和输出</b><br/>• 往副本发请求，比较 token 和响应字段<br/>• 拦住：模板、结束 token、解析器、采样参数"]
    L4["<b>四、数值</b><br/>• 同样的 token，比较每个位置的 logprob<br/>• 拦住：权重放错、导错了步数<br/>• 引擎没用上的 RoPE 参数"]
    OK["可以登记成候选版本"]
    L1 -->|"文件齐全"| L2 -->|"权重装全"| L3 -->|"token 一致"| L4 -->|"偏差在噪声以内"| OK
    classDef a fill:#e3f2fd,stroke:#1565c0;
    classDef b fill:#fff3e0,stroke:#ef6c00;
    classDef c fill:#e8f5e9,stroke:#2e7d32;
    class L1 a;
    class L2,L3,L4 b;
    class OK c;
```

### 2. 用哪里的卡

第一级不用 GPU。后三级要用，而线上的卡是满的：

| 跑什么 | 要几张 H100 | 在哪里跑 |
|---|---:|---|
| 第二、三级：FP8，上线的镜像和参数 | 2 | 训练集群 |
| 第四级：vLLM 上的 BF16 | 4 | 训练集群 |
| 第四级：训练框架的前向 | 沿用训练的配置 | 训练集群，训练作业结束时顺手跑 |

Table: 四级检查要用的卡

- **BF16 为什么要 4 张**：权重 141 GB，两张 80 GB 的卡放完权重，几乎不剩 KV 缓存的空间。
- **为什么放在训练集群**：checkpoint 就在那里，训练作业刚结束，卡还在手上。把验收排成训练作业的最后一步，不要等卡还回去再申请。
- **训练集群的卡型和线上不同**：第二、三级照样能跑，第四级的偏差里会多一份硬件差异。线上的那 2 张卡，等到下一篇做离线评测时再腾。

### 3. 第一级：文件齐全

safetensors 的文件头写明了每个张量的名字、类型、形状和位置，不用读数据就能查。脚本查五件事：

- [分片](#l1-shards)：每个文件的实际大小要等于头部算出来的大小，下载中断的文件在这里露出来；索引和分片里的张量名要一一对上。
- [逐层对照](#l1-layers)：80 层的结构一样，某一层比别的层少一个张量就是漏了，不用预先知道该有哪些名字。
- [scale 成对](#l1-scale)：每个 FP8 权重都要有同名的 `_scale`。
- [config](#l1-config)：除了量化配置、dtype 和版本号，其余字段都要和底座相同，SFT 有意改过的除外。RoPE 参数在新旧两种 transformers 里写法不同（`rope_scaling` 加 `rope_theta`，或者合成一个 `rope_parameters`），先并成一种再比。
- [文本](#l1-text)：最大的 token 编号要小于 `vocab_size`；`eos_token` 要在 `generation_config.json` 的列表里；模板的哈希要等于训练时记下的那个。

只用 Python 标准库，三个参数是目录、模板的哈希、底座的 `config.json`：

```python title="check_release_dir.py：只读文件头的检查"
import hashlib, json, pathlib, re, struct, sys
from collections import defaultdict

root, want_template, base = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
load = lambda name: json.loads((root / name).read_text())
errors = []

# !ref l1-shards +12
tensors = {}
index = load("model.safetensors.index.json")["weight_map"]
for shard in sorted(set(index.values())):
    path = root / shard
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    end = 8 + n + max(t["data_offsets"][1] for t in header.values())
    if path.stat().st_size != end:
        errors.append(f"{shard}: 文件大小 {path.stat().st_size}，头部要求 {end}")
    tensors.update(header)
for name in sorted(set(index) ^ set(tensors)):
    errors.append(f"索引和分片对不上：{name}")

# !ref l1-layers +7
layers = defaultdict(set)
for name in tensors:
    if m := re.match(r"model\.layers\.(\d+)\.(.+)", name):
        layers[int(m[1])].add(m[2])
common = set.union(*layers.values())
for i in range(load("config.json")["num_hidden_layers"]):
    for name in sorted(common - layers[i]):
        errors.append(f"第 {i} 层少了 {name}")

# !ref l1-scale +2
for name, t in tensors.items():
    if t["dtype"] == "F8_E4M3" and name + "_scale" not in tensors:
        errors.append(f"FP8 权重没有 scale：{name}")

# !ref l1-config +11
SKIP = {"quantization_config", "transformers_version", "_name_or_path", "torch_dtype", "dtype"}
def fields(cfg):                       # 两种写法的 RoPE 参数并成一种
    rope = {"rope_theta": cfg.pop("rope_theta", None)}
    rope.update(cfg.pop("rope_scaling", None) or {})
    rope.update(cfg.pop("rope_parameters", None) or {})
    return {**{k: v for k, v in cfg.items() if k not in SKIP}, "rope": rope}
ours, theirs = fields(load("config.json")), fields(json.loads(open(base).read()))
for k in sorted(set(ours) | set(theirs)):
    if ours.get(k) != theirs.get(k):
        errors.append(f"config 的 {k} 和底座不同：{ours.get(k)}，底座是 {theirs.get(k)}")

# !ref l1-text +10
tok = load("tokenizer_config.json")
ids = {t["content"]: t["id"] for t in load("tokenizer.json")["added_tokens"]}
if max(ids.values()) >= ours["vocab_size"]:
    errors.append(f"最大的 token 编号 {max(ids.values())} 超出 vocab_size {ours['vocab_size']}")
eos = load("generation_config.json")["eos_token_id"]
if ids[tok["eos_token"]] not in (eos if isinstance(eos, list) else [eos]):
    errors.append(f"generation_config 里没有 {tok['eos_token']}")
jinja = root / "chat_template.jinja"
template = jinja.read_text() if jinja.exists() else tok["chat_template"]
got = hashlib.sha256(template.encode()).hexdigest()
if got != want_template:
    errors.append(f"模板是 {got[:12]}，训练时用的是 {want_template[:12]}")

print(f"{len(tensors)} 个张量，{len(layers)} 层，{len(errors)} 个问题")
print("\n".join(errors))
```

拿公开的 FP8 仓库试。权重数据没有下载，只取了 15 个分片的真实文件头，后面补成同样大小的空洞文件。Meta 的底座仓库要申请权限，底座 config 就用这个仓库自己的，去掉量化配置。第一次用原样的目录；第二次制造三个错误：第 37 层去掉一个 `weight_scale`，config 里删掉 `rope_scaling`，期望的模板换成另一份：

```text title="检查脚本在公开 FP8 仓库文件头上的输出（Python 3.9，macOS）"
1283 个张量，80 层，0 个问题

1282 个张量，80 层，4 个问题
第 37 层少了 self_attn.q_proj.weight_scale
FP8 权重没有 scale：model.layers.37.self_attn.q_proj.weight
config 的 rope 和底座不同：{'rope_theta': 500000.0}，底座是 {'rope_theta': 500000.0, 'factor': 8.0, 'high_freq_factor': 4.0, 'low_freq_factor': 1.0, 'original_max_position_embeddings': 8192, 'rope_type': 'llama3'}
模板是 e10ca381b1cc，训练时用的是 21af9735911f
```

**查不出**：张量的内容。一个全是 0 的权重，也能通过这一级。

### 4. 第二级：权重装全

用准备上线的镜像和启动参数起一个副本。多加一个参数，让 vLLM 检查有没有参数没被文件里的张量填上：

```bash title="打开漏装检查，启动一个副本"
vllm serve /release/sft-tool-v7-3000-fp8 \
  --tensor-parallel-size 2 \
  --tool-call-parser sft_tool_v7 --tool-parser-plugin /release/sft-tool-v7-3000-fp8/sft_tool_v7.py \
  --enable-auto-tool-choice \
  --model-loader-extra-config '{"enable_weights_track": true}'
```

为什么要手动加？v0.35.0 的加载代码写得很清楚：

```python title="vllm/model_executor/model_loader/default_loader.py（v0.35.0 节选）"
# We only enable strict check for non-quantized models
# that have loaded weights tracking by default.
default_enable_weights_track = (
    model_config.quantization is None and loaded_weights is not None
)
enable_weights_track = (
    self.enable_weights_track
    if self.enable_weights_track is not None
    else default_enable_weights_track
)
```

没有量化的模型默认查，**量化的模型默认不查**。打开之后，少了 `weight_scale` 会以 `Following weights were not initialized from checkpoint` 退出。KV 缓存量化用的 scale 不在检查范围内，它们本来就允许缺，缺了用默认值。

第一级已经能查出缺 scale，这里还要再查，是因为两边看的东西不同：第一级看文件里有没有，这一级看引擎有没有用上。

**查不出**：名字和形状都对、内容放错的张量，例如第三章按行直接切开的 QKV。

### 5. 第三级：输入和输出一致

这一级查引擎的两端：对话拼成的 token 是不是训练时那一串，模型的输出有没有正确地停下来、解析出来。

**1、输入：和训练时的 token 逐个比。** 训练的数据处理代码在渲染样本时，顺手存下几百条 `messages`、`tools` 和最后的 token 编号，作为标准答案。验收时把同样的 `messages` 发给 `/tokenize`：

```python title="check_tokens.py：引擎渲染的 token 与训练时逐个比较"
import json, requests

URL = "http://localhost:8000/tokenize"
bad = 0
for line in open("golden_render.jsonl"):            # 训练的数据处理代码导出
    g = json.loads(line)
    got = requests.post(URL, json={
        "messages": g["messages"],
        "tools": g["tools"],
        "add_generation_prompt": True,
    }).json()["tokens"]
    want = g["prompt_token_ids"]
    if got != want:
        bad += 1
        i = 0
        while i < min(len(got), len(want)) and got[i] == want[i]:
            i += 1
        print(g["id"], f"第 {i} 个 token 起不同", got[i:i + 5], want[i:i + 5])
print("不一致：", bad)
```

要求是**完全相等**，一个 token 都不能差。样本要覆盖：有工具和没有工具、多轮、带工具返回结果、system 为空、中文和代码。

**2、输出：看停止原因和解析结果。** 用同一批样本，发 `/v1/chat/completions`，检查三个字段：

- `finish_reason`：应当是 `stop` 或 `tool_calls`。出现 `length` 的比例高，多半是少了一个结束 token。
- `tool_calls`：该调用工具的样本，这里不能为空，参数要能按工具的 JSON Schema 校验通过。
- `content`：不应当出现模板里的特殊标记，例如 `<|python_tag|>`。

**3、默认值：看启动日志。** `generation_config.json` 里的采样参数生效时，vLLM 会打印一行 `Default vLLM sampling parameters have been overridden by …`，把里面的值和预期比一下。

**查不出**：权重。token 全对、能停能解析，模型仍然可能算错。

### 6. 第四级：数值接近

给两个模型同样的一串 token，比较每个位置上「下一个 token 的 log 概率」（logprob）。不让模型自由生成，因为生成的文本只要有一个 token 不同，后面就无法逐个对照了。

比两次，每次只隔一步：

| 比较 | 确认什么 | 预期的偏差 |
|---|---|---|
| 训练框架 vs vLLM 上的 BF16 | 导出没有错，导的是第 3000 步 | 很小，来自两边实现不同 |
| vLLM 上的 BF16 vs FP8 | 量化没有错 | 比上一行大，但各种长度上差不多 |

Table: 两次数值比较

只比「训练框架 vs FP8」，偏差大了，分不清是导出还是量化的问题。

```python title="score.py：在给定的 token 上取每个位置的 logprob"
import json, sys
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    model_dir, tp, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    prompts = [json.loads(line)["token_ids"] for line in open("golden_text.jsonl")]
    llm = LLM(model_dir, tensor_parallel_size=tp)
    params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1)
    with open(out, "w") as f:
        for r in llm.generate([{"prompt_token_ids": p} for p in prompts], params):
            ids, rows = r.prompt_token_ids, r.prompt_logprobs
            lp, top = [], []
            for token, row in zip(ids[1:], rows[1:]):
                lp.append(row[token].logprob)
                top.append(max(row, key=lambda t: row[t].logprob))
            f.write(json.dumps({"logprob": lp, "top1": top}) + "\n")
```

```python title="compare.py：按位置分段汇总偏差"
import json, sys
from collections import defaultdict

BUCKETS = [(0, 1000), (1000, 8000), (8000, 32000), (32000, 10**9)]
diff, same = defaultdict(list), defaultdict(list)
for a, b in zip(open(sys.argv[1]), open(sys.argv[2])):
    a, b = json.loads(a), json.loads(b)
    for i, (x, y) in enumerate(zip(a["logprob"], b["logprob"])):
        k = next(k for k in BUCKETS if k[0] <= i < k[1])
        diff[k].append(abs(x - y))
        same[k].append(a["top1"][i] == b["top1"][i])
for k in BUCKETS:
    if diff[k]:
        n = len(diff[k])
        mean, top1 = sum(diff[k]) / n, sum(same[k]) / n
        print(k, f"平均偏差 {mean:.4f}  第一名相同 {top1:.2%}  {n} 个位置")
```

几处要注意：

- **`tp` 不同也会带来很小的偏差**：BF16 用 4 张卡，FP8 用 2 张。
- **样本里要有长文本**，至少几条超过 32K token。第四章的表说明，RoPE 的错误在短文本上看不见。第一级只比了文件里写的字段，引擎读错或没有用上，要到这里才露出来。
- **训练框架那一侧**用同一批 token 做一次前向，存成同样的格式。

**阈值怎样定**：不要抄一个固定的数。先把同一份 BF16 目录跑两遍，换一种请求顺序，得到的偏差就是引擎自己的噪声；再拿两次比较的结果和它对照。看偏差的**分布**比看平均值有用：

| 偏差的样子 | 多半是什么 |
|---|---|
| 所有位置都大，第一名几乎都不同 | 权重放错，或 scale 没有生效 |
| 位置越靠后越大 | `rope_theta`、`rope_scaling` |
| 只在特殊 token 附近大 | 模板或 tokenizer |
| 各处都有一点，第一名大多相同 | 量化或实现不同带来的正常偏差 |
| 不大不小，各处都有，换成第 2900 步的 checkpoint 反而更小 | 导错了步数 |

Table: 从偏差的分布找原因

**查不出**：模型本身好不好。四级都通过，只说明上线的是训练出来的那一个。它比线上的旧模型好还是差，由[《评测与发布》](/model-evaluation-and-release.html)回答。

## 八、不可变的版本

### 1. 一个版本包含三样东西

同一个权重目录，换一个引擎版本或者一个启动参数，输出就可能不同。所以要固定的是三样东西，缺一样都不能重现：

1. **权重目录**：第二章的整套文件，包括模板和 `generation_config.json`。
2. **引擎镜像**：vLLM、transformers、CUDA 库都在里面。
3. **启动参数**：并行方式、最大长度、解析器、KV 传输配置。自己写的解析器文件要放进权重目录或镜像，跟着一起算哈希；参数里只有路径，固定不了内容。

### 2. 为什么不能用路径和标签

`/release/latest`、`vllm:v0.35`、HF 仓库的 `main` 都是**名字**，名字指向的内容可以换。公开的 FP8 仓库就是例子：

| 日期（北京时间） | 提交 | 改了什么 |
|---|---|---|
| 2024-12-11 | `9069d043f499` | 上传权重 |
| 2026-06-10 | `f50dbad2c845` | 最近一次只改 README |
| 2026-12-03 | `88d60ad03332` | tokenizer 文件和底座模型同步：`tokenizer.json`、`special_tokens_map.json` 换了 |

Table: RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic 的三次提交

权重两年没有动，`main` 上的 tokenizer 文件却在 2026 年 12 月换过。这一次的改动不大：`tokenizer.json` 各字段的内容没变，`special_tokens_map.json` 去掉了 `pad_token`。但是按 `main` 拉取的两个副本，一个在 12 月 2 日启动，一个在 12 月 4 日启动，拿到的就不是同一份文件，日志里也看不出来。

> [!NOTE] 复制一份再改，不要原地改
> 新的导出写进新的目录。原地覆盖时，正在启动的副本可能读到一半新、一半旧的分片。

### 3. 三种按内容引用的办法

共同点是：引用里带着内容的哈希，内容变了，引用就变了。

| 办法 | 引用长什么样 | 适合 |
|---|---|---|
| HF 提交号 | `--revision 88d60ad033328d4c9d951ffa2cc8dd91cf36b70b`<br/>KServe：`hf://owner/model:<提交号>` | 权重放在 HF Hub 或兼容的内部仓库 |
| OCI 摘要 | `registry/llama-sft@sha256:…` | 已经有镜像仓库，想用同一套分发和权限 |
| 自建清单 | 对象存储目录 + 每个文件的 SHA-256 | 直接用对象存储或并行文件系统 |

Table: 三种按内容引用的办法

用 HF 提交号时，vLLM 的 tokenizer 默认跟着 `--revision` 走。如果用 `--tokenizer` 另外指定了仓库，就要用 `--tokenizer-revision` 单独固定它。

自建清单只要几行：

```python title="make_manifest.py：给发布目录做清单"
import hashlib, json, pathlib, sys

root = pathlib.Path(sys.argv[1])
files = {}
for path in sorted(root.rglob("*")):
    if path.is_dir() or path.name == "MANIFEST.json":
        continue
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    name = str(path.relative_to(root))
    files[name] = {"sha256": h.hexdigest(), "size": path.stat().st_size}

text = json.dumps(files, indent=2, sort_keys=True)
(root / "MANIFEST.json").write_text(text)
print("manifest id:", hashlib.sha256(text.encode()).hexdigest()[:16])
```

清单的哈希固定了**权重目录**，目录就用它命名。副本下载完，照着清单再算一遍，不一致就不启动。

一个版本还包括镜像和启动参数，所以**版本编号**要把三样合起来再算一次：

```python title="release_id.py：三样合成一个版本编号"
import hashlib, json

release = {
    "manifest": "5b1d7e0a94c2f638",                  # 上面算出的清单哈希
    "image": "registry/vllm@sha256:…",               # 镜像摘要，不用标签
    "args": ["--tensor-parallel-size", "2", "--tool-call-parser", "sft_tool_v7",
             "--fingerprint-mode", "custom", "--fingerprint-value", "$RELEASE_ID"],  # 其余参数略
}
text = json.dumps(release, sort_keys=True)
print("release id:", hashlib.sha256(text.encode()).hexdigest()[:16])
```

参数里要写版本编号的地方，先写成占位符 `$RELEASE_ID`，算完再换成真值，否则编号会依赖它自己。

从文件到编号，再到用编号的地方：

![从文件清单到版本编号，再到三处引用（哈希为示意）](/img/in-post/from-checkpoint-to-servable-model-release-id.svg)

**说明**：

- **目录名用清单的哈希**：只升级引擎、只改一个参数，清单不变，权重不用再复制一份。
- **其余三处用版本编号**：三样里改了任何一样，编号就变，指标和日志里才分得出是哪一个。

### 4. 共享的 KV 缓存也要按版本隔开

多个副本可以共用一个外部的 KV 存储，见[《KV 分层与共享》](/tiered-and-shared-kv-cache.html)。副本用「前缀 token 的哈希」去找已经算好的 KV。**这个哈希不包含权重**，vLLM 的休眠模式文档也直接写了 `Block hashes do not cover the weights`。

vLLM v0.35.0 的 MooncakeStore 连接器，用这样的键：

```text
{cache_prefix}@{模型路径的最后一段}…@{前缀 token 的哈希}
```

`cache_prefix` 默认是空的。两个版本的目录如果只有中间一段不同，最后一段相同，就会互相读到对方的 KV：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：路径末段相同、共用一个 KV 存储时，新版本读到旧权重算出的 KV
flowchart TB
    A["<b>旧版本副本</b><br/>• 路径 /models/v6/llama-sft<br/>• 用 v6 的权重算出这段前缀的 KV"]
    S["<b>共用的 MooncakeStore</b><br/>键：llama-sft…@9f3c…"]
    B["<b>新版本副本</b><br/>• 路径 /models/v7/llama-sft<br/>• 同样的前缀，算出同样的键<br/>• 命中，直接拿来用"]
    C["<b>结果</b><br/>• v6 的 KV 接上 v7 的权重<br/>• 不报错，回答变差"]
    A -->|"写入"| S -->|"读出"| B --> C
    classDef old fill:#e3f2fd,stroke:#1565c0;
    classDef store fill:#f5f5f5,stroke:#616161;
    classDef bad fill:#ffcdd2,stroke:#c62828;
    class A old;
    class S store;
    class B,C bad;
```

`cache_prefix` 设成 `auto` 能隔开上图这种情况，因为它把完整的模型路径、镜像标签、revision、量化方式都算了进去。但官方文档写明它**不包含权重文件**：路径不变、只换了内容（例如都挂在 `/models/current`），前缀还是一样。把版本编号直接写进去最稳妥：

```bash title="用版本编号隔开 KV 缓存"
vllm serve /models/5b1d7e0a94c2f638 \
  --served-model-name llama-70b \
  --kv-transfer-config '{"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both",
     "kv_connector_extra_config": {"cache_prefix": "3f9a2c71b0d84e55"}}'
```

`5b1d…` 是权重目录的清单哈希，`3f9a…` 是版本编号，都由第 3 节算出（示意）。

### 5. 从一条响应查到版本

线上出现一条坏回答，要能查到是哪个版本给的。OpenAI 格式的响应里有一个 `system_fingerprint` 字段，启动时把版本编号填进去：

```bash title="让每个响应带上版本编号"
vllm serve /models/5b1d7e0a94c2f638 \
  --fingerprint-mode custom --fingerprint-value 3f9a2c71b0d84e55   # 其余参数同上
```

不设的话，vLLM 默认填自己的版本号加一段配置的哈希。这段哈希不包含 tokenizer，也不包含权重的内容，换了权重也可能不变，不能当版本号用。

## 九、版本登记

### 1. 一条登记记录

有了编号，还要能回答：它从哪来，查过什么，现在能不能用。一条记录写这些字段：

```yaml title="一条版本登记记录（哈希和路径为示意）"
release_id: 3f9a2c71b0d84e55            # 清单、镜像、参数三样的哈希，全局唯一
status: candidate
source:
  run: sft-tool-v7                      # 训练任务
  step: 3000
  weights: current                      # current 或 ema
  base: meta-llama/Llama-3.3-70B-Instruct
  dataset: tool-sft-2026w50
artifact:
  uri: s3://models/5b1d7e0a94c2f638/    # 目录用清单的哈希命名
  size_bytes: 72669806592
  chat_template_sha256: 21af9735911f…
quantization:
  scheme: FP8_DYNAMIC
  tool: llm-compressor 0.16.0
  bf16_baseline: s3://models/8c07d1e2aa4b9f36/
engine:
  image: registry/vllm@sha256:…         # 摘要，不用标签
  args: ["--tensor-parallel-size", "2", "--tool-call-parser", "sft_tool_v7",
         "--tool-parser-plugin", "/models/5b1d7e0a94c2f638/sft_tool_v7.py",
         "--enable-auto-tool-choice"]
checks:                                 # 第七章四级检查的结果
  files: {passed: true, report: s3://…}
  load: {passed: true, report: s3://…}
  io: {passed: true, golden: golden_render@5d2e…}
  numeric: {passed: true, golden: golden_text@a7c1…}
previous: 1b6e90c4d2f7a388              # 回滚到哪一个
```

**说明**：

- `source` 让人能从线上版本追到训练的某一步，反过来也能查到一次训练产出了哪些版本。
- `bf16_baseline` 指向量化前的目录。半年后要换量化格式，不用重新导出。
- `checks` 里记下标准样本的哈希。样本换了，旧的「通过」就不能和新的直接比。
- `previous` 写明回滚目标，出事时不用现找。

### 2. 状态怎样变

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一个版本从登记到退役的状态变化
flowchart TB
    A["<b>候选 candidate</b><br/>通过了四级检查"]
    B["<b>已评测 evaluated</b><br/>评测结果够好，可以灰度"]
    C["<b>线上 serving</b><br/>至少一个副本在接流量"]
    D["<b>可回滚 standby</b><br/>• 不接流量<br/>• 权重留在能快速取到的地方"]
    E["<b>已退役 retired</b><br/>• 删掉大文件<br/>• 登记记录和清单保留"]
    X["<b>拒绝 rejected</b><br/>写明原因"]
    A -->|"离线评测通过"| B
    A -.->|"评测不通过"| X
    B -->|"第一个副本上线"| C
    C -->|"被新版本换下"| D
    D -.->|"回滚"| C
    C -.->|"灰度失败"| X
    D -->|"过了回滚窗口"| E
    classDef n fill:#e3f2fd,stroke:#1565c0;
    classDef on fill:#e8f5e9,stroke:#2e7d32;
    classDef off fill:#eceff1,stroke:#607d8b;
    classDef bad fill:#ffcdd2,stroke:#c62828;
    class A,B n;
    class C,D on;
    class E off;
    class X bad;
```

- **谁来改状态**：发布流水线，不靠人手改。每一步的触发、门槛和批准人，见[《评测与发布》](/model-evaluation-and-release.html#九把发布流程固定下来)。
- **没通过验收的**：不登记成候选，检查报告发给这次训练的负责人，由他决定重新导出还是重新训练。
- **其余字段写进去就不再改**。检查结果有变化，追加一条，不覆盖旧的。

灰度期间会有两个版本同时是「线上」。登记里的状态要由发布系统去改，并且定期和真实情况核对：从每个副本取一个响应，看 `system_fingerprint` 是不是登记里的编号。登记写着新版本，实际还有一个副本没有换，是很常见的不一致。

现成的登记组件有 Kubeflow Hub（原 Model Registry，2026-10 的 v0.3.18 仍标为 Alpha）、MLflow 的模型注册表等；用一张数据库表也能实现上面这些字段。

### 3. 旧版本留多久

回滚要的是「能快速拿到」，不只是「没有删」。留多久，取决于过多久还可能要退回去：

- **回滚窗口以内**：权重留在节点本地盘或并行文件系统。例子要求两周内能回滚，就留满两周。
- **窗口以后**：删掉 FP8 目录和本地副本，对象存储里留 BF16 基线。
- **一直保留**：登记记录、清单和检查报告。它们很小，查历史问题要用。

放在哪一层存储决定回滚要多久，[《评测与发布》](/model-evaluation-and-release.html#八回滚要多久)的第八章会用这个时间来算。

## 十、本文小结

- 训练 checkpoint 要变成引擎能读的目录，经过四步：挑出权重、合并分片、改名和拆分、量化。权重以外还要 config、tokenizer、模板、generation config，这些常从底座抄来。
- 引擎加载时只核对名字和形状。内容放错、模板过期、RoPE 参数不对、解析器不配，都能正常启动、返回 200。
- SFT 改了工具调用的格式，要一起换的有模板、结束标记和解析器；新增 token 还要扩 embedding、`lm_head` 和 `vocab_size`。
- vLLM v0.35.0 默认**不检查量化模型有没有漏装的权重**，要加 `enable_weights_track`。
- 验收分四级：文件、装载、输入输出、数值。数值比较拆成「训练 vs BF16」和「BF16 vs FP8」两次，样本里要有长文本。
- 版本等于权重目录、引擎镜像和启动参数，都用内容的哈希引用。共享的 KV 缓存也要用版本编号隔开。

**落地顺序**：

1. 让训练代码导出标准样本：几百条渲染后的 token，和一批带长文本的 token 序列。
2. 把第一级检查接进导出流程，不通过就不生成清单。这一级不要 GPU，最先做。
3. 目录用清单的哈希命名；清单、镜像、参数合起来算出版本编号，登记表、KV 缓存前缀、`system_fingerprint` 都用它。
4. 加上第三、四级检查，先攒几次正常发布的偏差，再定阈值。

## 十一、自测

1. 一个 FP8 目录少了第 37 层 `q_proj` 的 `weight_scale`，用 vLLM v0.35.0 的默认参数启动，会报错吗？

   <details markdown="1"><summary>答案</summary>

   不会。漏装检查默认只对没有量化的模型打开。要加 `--model-loader-extra-config '{"enable_weights_track": true}'`，或者在启动之前用文件头检查查出来。

   </details>

2. Llama-3.3-70B 的 BF16 目录有 723 个张量，每层有 7 个线性层，共 80 层。只量化这些线性层的 FP8 动态量化目录应当有多少个张量？

   <details markdown="1"><summary>答案</summary>

   723 + 7 × 80 = 1283 个。每个量化的权重多一个 `weight_scale`；激活的 scale 是推理时现算的，不在文件里。

   </details>

3. `linear_qkv.weight` 的形状是 (10240, 8192)，为什么是 10240 行？

   <details markdown="1"><summary>答案</summary>

   64 个 Q 头加 8 个 K 头、8 个 V 头，共 80 个头，每个头 128 维，80 × 128 = 10240。

   </details>

4. 导出时丢了 `rope_scaling`。用十条短对话试了一遍，回答都正常，能说明没问题吗？

   <details markdown="1"><summary>答案</summary>

   不能。相距 100 个 token 时，最大的角度偏差只有 0.09 弧度；相距 8000 个 token 时是 7.1 弧度。要用几千到几万 token 的文本比较 logprob。

   </details>

5. FP8 和训练框架的 logprob 偏差很大，下一步比什么？

   <details markdown="1"><summary>答案</summary>

   比 vLLM 上的 BF16 和训练框架。偏差小，问题在量化；偏差也大，问题在导出。

   </details>

6. 权重和模板都没动，只把 vLLM 从 v0.34 升到 v0.35。目录名要不要变，版本编号要不要变？

   <details markdown="1"><summary>答案</summary>

   目录名不变，它是清单的哈希，文件没有变。版本编号要变，因为镜像的摘要变了；不变的话，指标和日志里分不出新旧两个版本。

   </details>

7. 新旧两个版本放在 `/models/v6/llama-sft` 和 `/models/v7/llama-sft`，共用一个 MooncakeStore，`cache_prefix` 没有设置。会出什么问题？

   <details markdown="1"><summary>答案</summary>

   键里只有路径的最后一段 `llama-sft`，两个版本相同；前缀 token 的哈希又不包含权重。新版本会读到旧权重算出的 KV，不报错，但结果不对。把版本编号写进 `cache_prefix`。

   </details>

8. 两个副本的 `system_fingerprint` 相同（没有设置 `--fingerprint-mode`），能说明权重是同一份吗？

   <details markdown="1"><summary>答案</summary>

   不能。默认值是 vLLM 版本加配置的哈希，不含权重文件的内容，也不含 tokenizer。

   </details>

[^q0]: 先从 checkpoint 里挑出权重、去掉优化器状态，合并分片，把训练框架的名字换成 HF 的名字并拆开融合的 QKV，转成 BF16 写成 safetensors；再换上 SFT 用的模板和结束标记，放进认得新格式的解析器；最后量化成 FP8，多出每个权重一个的 `weight_scale` 和 `quantization_config`。导出工具默认从底座复制 tokenizer 和模板，新模板要自己放进去。详见[第三章](#三权重从训练分片到-safetensors)、[第四章](#四权重以外的文件)、[第五章](#五量化fp8-多出来的两样东西)。

[^q1]: 做四级检查：只读文件头，确认张量齐全、scale 成对、config 与底座一致、模板哈希正确；打开 `enable_weights_track` 启动，确认没有漏装；用训练时存下的样本比较 token，并看停止原因和工具调用解析；最后在同样的 token 上比较 logprob，先比训练框架和 BF16，再比 BF16 和 FP8，样本里要有几万 token 的长文本。能启动、能聊天只说明名字和形状对。详见[第七章](#七验收查出不报错的错误)。

[^q2]: 版本由权重目录、引擎镜像、启动参数三样组成，都用内容的哈希引用：HF 提交号、OCI 摘要，或自建清单的 SHA-256。副本下载后照清单核对，哈希一致就是同一份。登记里写明回滚目标，并在两周的回滚窗口内保留权重。路径、标签和 `main` 分支都不能保证内容不变。详见[第八章](#八不可变的版本)、[第九章](#九版本登记)。
