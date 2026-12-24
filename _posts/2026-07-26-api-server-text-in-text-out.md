---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（12）：API Server：文本进、文本出
date: 2026-07-26 12:00:00
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-24
---

> **更新 @2026-12-24**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。


引擎只认 token：进去的是一串 token id，出来的也是一串 token id。客户端用的却是 messages、tools、`content`、`tool_calls`。两边的翻译全在 API Server 进程里完成，调度器和 GPU 都不参与。

这一层不花 GPU，却是线上"工具从来不被调用""模型停不下来""`tool_calls` 是空的"最常出事的地方，而且多数不报错：HTTP 200，内容不对。[《请求形态的扩展》](/request-shapes-multi-lora-and-multimodal.html)和[《输出在变》](/output-changes-sampling-and-structured-output.html)讲的是请求的差异怎样进到引擎里面；本篇讲引擎外面的这一头一尾：

> **messages、工具定义和图片怎样变成引擎看到的那串 token id？[^q0] 模板和模型不配时会坏在哪里？[^q1] 引擎吐出的 token 又怎样变成 `content`、`reasoning` 和 `tool_calls`？[^q2] 这和结构化输出是什么关系？[^q3]**

## 一、总览：同一个进程里的一进一出

### 1. 本篇的主线：一次工具调用走完一个来回

本篇按一个请求经过 API Server 的顺序组织：先是进（第二章），再是出（第三章）。两章用同一个例子：Qwen2.5-7B-Instruct，带一个 `get_weather` 工具，问"那广州呢？"。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个带工具的请求先变成 232 个 token，引擎回 20 个 token，再切成响应字段
flowchart TB
    subgraph API["API Server 进程"]
        direction TB
        C2["<b>进：messages 怎样变成 token id（第二章）</b><br/>• chat template 渲染对话与工具定义<br/>• 分词，展开图片占位<br/>• 例子：5 条消息加 1 个工具 → 232 个 token"]
        C3["<b>出：token 怎样切成响应字段（第三章）</b><br/>• 增量还原文本，检查停止条件<br/>• 先切推理，再抠工具调用<br/>• 例子：20 个 token → 函数名加 6 段参数"]
    end
    ENG["<b>EngineCore 与 Worker</b><br/>只看到 token id"]
    C2 -- "232 个 token id" --> ENG
    ENG -- "每步一个新 token，共 20 个" --> C3
    classDef io fill:#eef5ff,stroke:#5880b4;
    classDef eng fill:#f5f5f5,stroke:#616161;
    class C2,C3 io;
    class ENG eng;
```

**说明**：

- **进**（[第二章](#二进messages-怎样变成-token-id)）：chat template 把对话和工具定义按模型训练时的格式拼成文本，再分词。模板配错时请求照样成功，只是模型看不懂；
- **出**（[第三章](#三出一串-token-怎样切成-contentreasoning-与-tool_calls)）：每来一步新 token 就还原一段文本，由推理解析器和工具解析器切到对应字段；
- 两头由同一份约定连着：模板教给模型的工具格式，就是解析器要认的格式。需要格式有保证时，`tool_choice` 会在进引擎前变成一条结构化输出约束（[第三章第 6 节](#6-和结构化输出的关系约束在前解析在后)）。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 进：messages 怎样变成 token id | 请求带进来的字段<br/>渲染流水线：从 HTTP 请求到 `EngineCoreRequest`<br/>chat template 从哪来、content format<br/>实例：两轮对话加一个工具的渲染结果<br/>模板与模型不配时的五种故障 |
| 三 | 出：token 怎样切成响应字段 | 解析在哪个进程跑、由哪些参数打开<br/>一个 delta 怎样流过解析器<br/>reasoning parser 与 tool parser<br/>实例：流式输出一个工具调用<br/>与结构化输出的关系 |
| 四 | 本文小结 |  |
| 五 | 自测 | 4 道题 |

Table: 本文的章节安排

## 二、进：messages 怎样变成 token id

> **一个 `/v1/chat/completions` 请求带着对话、工具定义和图片进门，它是怎么变成引擎看到的那串 token id 的？[^q0] 模板和模型不配时会坏在哪里？[^q1]**

[《鸟瞰 vLLM》](/vllm-request-lifecycle-overview.html)说"API Server 把请求变成 token id"时一笔带过。这一步全在 API Server 进程里，引擎侧（Scheduler、KV Cache、Worker）从头到尾只看到 `prompt_token_ids`；可模型能不能读懂这串 token，取决于它是不是按训练时的格式拼出来的。

### 1. 每个请求带进来什么

下面这些都是**请求自己的**，同一个 batch 里的请求可以各不相同：

| 请求字段 | 它影响什么 | 默认值（v0.27.1） |
|---|---|---|
| `messages` | 对话轮次：system / user / assistant / tool，assistant 轮里可以带历史 `tool_calls` | —— |
| `tools` | 工具定义（函数名、描述、参数的 JSON schema），由模板渲染进 prompt | 无 |
| `tool_choice` | `none` / `auto` / `required` / 点名某个函数；决定输出侧是否解析、是否加约束（第三章第 6 节） | 没有 `tools` 时 `none`，有 `tools` 时 `auto` |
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
    mm["<b>_process_multimodal()</b><br/>• HF processor：一个占位 → N 个<br/>• 产出 PlaceholderRange（《请求形态的扩展》）"]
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
5. **多模态展开。** `process_for_engine_async()` → `_process_tokens()` → `_process_multimodal()`：有图时调模型的 `BaseMultiModalProcessor.apply()`，把模板写下的一个占位换成 N 个、记下 `PlaceholderRange`——这是[《请求形态的扩展》第三章第 1 节](/request-shapes-multi-lora-and-multimodal.html#1-输入处理流水线hf-processor-的复用与缓存)的流水线，它接在模板之后。
6. **按工具设置改写请求。** 回到 `preprocess_chat()`，如果配了 tool / reasoning parser 且 `tool_choice` 不是 `none`，`Parser.adjust_request()` 有机会改写请求本身：`required` 或点名函数会被写成一个结构化输出约束，Hermes parser 还会把 `skip_special_tokens` 置为 `False`。这些改写影响的是输出，[第三章第 6 节](#6-和结构化输出的关系约束在前解析在后)再展开。
7. **进引擎。** 回到 `_create_chat_completion()`：`to_sampling_params()` 生成 `SamplingParams`，`engine_client.generate()` → `AsyncLLM.add_request()`（`v1/engine/async_llm.py`）→ `InputProcessor.process_inputs()`（`v1/engine/input_processor.py`）组装 `EngineCoreRequest`。这里有一处和模板直接相关：`SamplingParams.update_from_generation_config()` 把 tokenizer 的 `eos_token_id` 和模型 `generation_config.json` 里的 `eos_token_id`（可以是一个列表）并成停止集合——模板用哪个 token 结束一轮，这个 token 就必须在集合里。组装好的 `EngineCoreRequest` 由 `AsyncMPClient.add_request_async()`（`v1/engine/core_client.py`）经 ZMQ 发往 EngineCore 进程；`generate()` 这个协程则留在 API Server 里，等这个请求的输出回来（[第三章第 1 节](#1-解析在哪个进程里跑由哪些参数打开)）。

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

Qwen2.5-VL 的 `get_placeholder_str("image", i)`（`model_executor/models/qwen2_5_vl.py`）返回的就是 `<|vision_start|><|image_pad|><|vision_end|>`——所以两条路写下的文本相同，区别只在位置：`string` 格式默认把图片集中放到文字前面（开了 `interleave_mm_strings` 才按原顺序交错），`openai` 格式由模板按内容块顺序摆。这时 prompt 里只有**一个** `<|image_pad|>`；分词之后、第 2 节的第 5 步里，Qwen2-VL 的处理器才按这张图的分辨率把它换成 N 个（1024×1024 → 1369 个），这正是[《请求形态的扩展》第三章第 2 节](/request-shapes-multi-lora-and-multimodal.html#2-多模态-token-与占位符如何进入-prompt)"先占位、再覆盖"里那段占位区间的来历。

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

1. **系统段与工具定义。** 请求里没有 system 消息，模板补上默认的一句；因为有 `tools`，模板把每个工具 `tojson` 成一行放进 `<tools></tools>`，再写一段格式说明，教模型用 `<tool_call>` 包一个 `{"name": …, "arguments": …}` 的 JSON 来调用——**这段说明就是模型的工具调用格式**，输出侧的 `hermes` parser 认的正是它（[第三章](#三出一串-token-怎样切成-contentreasoning-与-tool_calls)）。同一段对话不带 `tools` 渲染只有 100 个 token：工具定义和说明占了 132 个，而且放在 prompt 的最前面。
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

**4、思考开关传错地方：推理模型不按预期思考。** Qwen3 的模板认 `enable_thinking`：为 `false` 时在助手轮开头直接写上一段空的 `<think>\n\n</think>\n\n`，模型跳过思考。这个开关只能经 `chat_template_kwargs`（或 `--default-chat-template-kwargs`、`reasoning_effort`）进模板；传给一个不引用这个变量的模板，会在第 2 节第 3 步被静默过滤，请求照常成功。它还会影响输出：prompt 末尾已经出现 `</think>`，API Server 据此判定"推理已结束"，结构化输出从第一个 token 就生效（[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html)、[本篇第三章第 3 节](#3-reasoning-parser按-token-id-找结束标记)）。

**5、工具格式和输出 parser 不配：模型调了工具，客户端收不到。** 模板教给模型的调用格式，必须是 `--tool-call-parser` 认的格式。Qwen2.5 的模板教的是 `<tool_call>` 包 JSON，对应 `hermes`；配成 `llama3_json`，parser 在构造时找不到它要的 `<|python_tag|>` token，每个 chat 请求都失败。更隐蔽的是格式对了一半：模型偶尔不包 `<tool_call>`、直接输出一段 JSON，`hermes` 不认，这段 JSON 就作为 `content` 原样返回。这一段在输出侧，[第三章](#三出一串-token-怎样切成-contentreasoning-与-tool_calls)展开。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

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

</details>

## 三、出：一串 token 怎样切成 content、reasoning 与 tool_calls

[《输出在变》](/output-changes-sampling-and-structured-output.html)讲的是引擎"采出哪个 token"。客户端拿到的却不是 token：OpenAI 协议里一条 assistant 消息有 `content` 和 `tool_calls` 两个字段，vLLM 再加一个 `reasoning`（推理模型的思考过程；旧名 `reasoning_content`，v0.27.1 的响应里叫 `reasoning`）。同一串采出来的 token 要被切成这几段，才能变成客户端认识的响应——这一步不改变任何 token，却是线上"工具调用失败"最常出事的地方。

> **采出来的 token 是怎么变成 `content`、`reasoning` 和 `tool_calls` 的？[^q2] 这和结构化输出是什么关系？[^q3]**

### 1. 解析在哪个进程里跑，由哪些参数打开

解析发生在 **API Server 进程**，不在 EngineCore 里（进程划分见[《鸟瞰 vLLM》的进程视图](/vllm-request-lifecycle-overview.html#三进程视图谁在什么进程里如何交互)）。EngineCore 每步把各请求的新 token id 经 `EngineCoreOutputs` 发回；API Server 的 `OutputProcessor`（`vllm/v1/engine/output_processor.py`）为每个请求维护一个 `IncrementalDetokenizer`（`vllm/v1/engine/detokenizer.py`），增量地把 token id 还原成文本、检查 `stop` 字符串，因停止 token 结束时把这个 token 留在 `token_ids` 里、但不写进文本；`skip_special_tokens`（默认 `true`）决定特殊 token 的文本删不删。`OpenAIServingChat` 拿到这一步的 `delta_text` 和 `delta_token_ids` 后交给解析器：流式请求每个 delta 调一次 `Parser.parse_delta()`（在 `chat_completion_stream_generator()` 里），非流式请求在生成结束后对全文调一次 `Parser.parse()`（在 `chat_completion_full_generator()` 里）。

这几样东西挂在 API Server 进程里两类常驻的 asyncio 协程上：

1. **每个请求一个 `AsyncLLM.generate()`。** 它先 `add_request()`：`InputProcessor.process_inputs()` 构造 `EngineCoreRequest`（第二章的渲染流水线），`AsyncMPClient.add_request_async()` 经 ZMQ 发给 EngineCore；然后在这个请求自己的 `RequestOutputCollector` 上 `await`，取到一个 `RequestOutput` 就交给上层 `OpenAIServingChat` 的生成器解析、写成 SSE。客户端断开时这个协程被取消，`generate()` 随即 `abort` 掉请求。
2. **全局一个 `output_handler()`**（`AsyncLLM._run_output_handler()` 创建）。它循环 `await engine_core.get_output_async()` 取每一步的 `EngineCoreOutputs`，按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 分块交给 `OutputProcessor.process_outputs()`，块与块之间 `await asyncio.sleep(0)` 让出事件循环；`process_outputs()` 增量 detokenize 后把各请求的 `RequestOutput` 推进它们各自的 collector。因 stop 字符串结束的请求，由这里反向发 abort 给 EngineCore——GPU 那边可能已经为它多算了一步。

```text title="API Server 进程里的调用栈"
API Server 进程                              vllm/entrypoints/, vllm/v1/engine/
└─ create_chat_completion()                  chat_completion/serving.py
   └─ AsyncLLM.generate()                    async_llm.py（每个请求一个协程）
      ├─ add_request()
      │  ├─ InputProcessor.process_inputs()  input_processor.py   tokenize
      │  └─ AsyncMPClient.add_request_async() core_client.py      ZMQ 发送 ↓
      └─ await RequestOutputCollector.get()  ◀─ output_handler() 协程 ↑（全局一个）
         └─ OutputProcessor.process_outputs() output_processor.py detokenize
```

所以 detokenize 和 stop 字符串检查跑在全局那一个 `output_handler()` 里，解析器跑在每个请求自己的消费链上；两者共用一个事件循环。

这里的 `Parser`（`vllm/parser/abstract_parser.py`）是一个组合：`ParserManager.get_parser()`（`vllm/parser/parser_manager.py`）按启动参数从两个注册表各取一个类——`ReasoningParserManager`（`vllm/reasoning/`）里的推理解析器、`ToolParserManager`（`vllm/tool_parsers/`）里的工具解析器——拼成一个 `DelegatingParser` 子类（gpt-oss 走 `HarmonyParser`，Kimi K3 走 `KimiK3Parser`）。服务端只持有类；每个请求（流式下 `n > 1` 时每个 choice）构造自己的实例，流式状态 `StreamState` 跟着实例走。

| 参数 | 作用 | 默认（v0.27.1） |
|---|---|---|
| `--reasoning-parser <名字>` | 选推理解析器；`EngineArgs` 把同一个值写进 `StructuredOutputsConfig.reasoning_parser`，EngineCore 也用它（第 3 节） | 空：不切分推理 |
| `--enable-auto-tool-choice` | 打开工具解析；不开时 `ParserManager.get_tool_parser()` 直接返回 `None`，只配 `--tool-call-parser` 不起作用 | 关 |
| `--tool-call-parser <名字>` | 选工具解析器；开了上一项却没配它，启动时报错 | 无 |
| `--tool-parser-plugin` / `--reasoning-parser-plugin` | 从一个 Python 文件注册自定义解析器 | 空 |
| 请求字段 `include_reasoning` | `false` 时丢弃 `reasoning`，流式下连 logprobs、token id 也不发（防止从里面还原出推理内容） | `true` |
| 请求字段 `skip_special_tokens` | detokenize 时是否删掉特殊 token；`hermes` 解析器在请求带工具时把它改成 `false` | `true` |

Table: 打开输出解析的参数

解析器名字写错，启动时就报 `TypeError`（"has not been registered"）；名字对、却和模型的 tokenizer 不配，要到请求来时才暴露：`BaseThinkingReasoningParser` 在构造时到词表里找 `<think>` / `</think>`，找不到抛 `RuntimeError`（Qwen2.5-7B-Instruct 的词表里没有 `<think>`，它会被切成 `[13708, 766, 29]` 三个普通 token）；`llama3_json` 的工具解析器同样在构造时找 `<|python_tag|>`。实例是每个请求构造的，所以这类错误表现为每个 chat 请求都失败。

成本上，解析是 API Server 进程里的纯 Python：每个请求每个 delta 跑一遍。它和采样、结构化输出的 bitmask 都不在一个进程，不占 EngineCore 的调度循环，但会占 API Server 的 CPU——大量流式请求同时调工具时，加 `--api-server-count` 摊开的正是这一段。

### 2. 一个 delta 怎么流过解析器

```mermaid
%% 图：一步采出的 token 在 API Server 进程里变成 OpenAI 响应字段
flowchart TB
  core["<b>EngineCore 进程</b><br/>EngineCoreOutputs：每个请求本步的新 token id"]
  subgraph api["API Server 进程"]
    direction TB
    det["<b>OutputProcessor + IncrementalDetokenizer</b><br/>• 增量 detokenize 出 delta_text<br/>• 检查 stop 字符串，停止 token 不进文本<br/>• 按 skip_special_tokens 删特殊 token"]
    rp{"推理已结束？<br/>StreamState.reasoning_ended"}
    rs["<b>ReasoningParser</b><br/>• extract_reasoning_streaming() 切出 reasoning<br/>• is_reasoning_end_streaming() 看到结束标记就切换阶段"]
    tp["<b>ToolParser</b><br/>• auto：extract_tool_calls_streaming()<br/>• required / 点名函数：JSON 路径或同一个解析器"]
    dm["<b>DeltaMessage</b><br/>• reasoning<br/>• content<br/>• tool_calls"]
    sse["<b>SSE chunk</b><br/>choices#91;0#93;.delta，最后一块带 finish_reason"]
    det --> rp
    rp -- "否" --> rs
    rp -- "是" --> tp
    rs -- "结束标记之后的文本" --> tp
    rs --> dm
    tp --> dm --> sse
  end
  core -- "ZMQ" --> det
```

`DelegatingParser.parse_delta()` 把一个流分成两个阶段：

1. **推理阶段。** 配了推理解析器、且推理还没结束时，delta 交给 `ReasoningParser.extract_reasoning_streaming()`，切出 `reasoning` 和（如果结束标记就在这个 delta 里）标记之后的 `content`。`is_reasoning_end_streaming()` 一旦在本步新 token 里看到结束标记，`StreamState.reasoning_ended` 置真。
2. **工具阶段。** 推理结束后（没配推理解析器时从第一个 token 起），文本交给工具解析器。切换的那一步，工具解析器看到的累计文本**从结束标记之后重新开始**（`tool_call_text_started` 把 `previous_text` 清空）——所以模型在思考里写的 `<tool_call>` 不会被当成调用。两种解析器都没配时，delta 原样作为 `content`。

开投机解码时一步可能接受好几个 token，`delta_text` 就是这几个 token 拼起来的文本；解析器的分支都按"本步新增了哪些 token / 文本"写，不假设每步一个。流结束（`finished=True`）时 `finalize_generation()` 收尾：推理没结束就被截断的，某些推理解析器把已有文本补发为 `content`；工具参数里已解析、还没发出去的部分在最后一块补齐。

### 3. reasoning parser：按 token id 找结束标记

`ReasoningParser`（`vllm/reasoning/abs_reasoning_parsers.py`）的接口分两组：`extract_reasoning()` / `extract_reasoning_streaming()` 切文本，给 API Server 用；`is_reasoning_end()` / `is_reasoning_end_streaming()` / `extract_content_ids()` 判断边界，API Server 和 EngineCore 都用。大多数"思考包在一对标记里"的模型继承 `BaseThinkingReasoningParser`（`vllm/reasoning/basic_parsers.py`），子类只给出 `start_token` / `end_token`。以 `deepseek_r1`（`DeepSeekR1ReasoningParser`，标记是 `<think>` / `</think>`；vLLM 文档也把它列给 QwQ-32B）为例，流式切分看的是 token id 而不是字符串匹配：

| 之前的 token 里 | 本步新 token 里 | 本步发出 |
|---|---|---|
| 有 `<think>`，也有 `</think>` | —— | 全部是 `content` |
| 有 `<think>`，没有 `</think>` | 有 `</think>` | 标记前是 `reasoning`，标记后是 `content` |
| 有 `<think>`，没有 `</think>` | 没有 `</think>` | 全部是 `reasoning` |
| 没有 `<think>` | 有 `<think>` | 标记之间是 `reasoning`，`</think>` 之后是 `content` |
| 没有 `<think>` | 没有 `<think>` | 基类：`content`；`deepseek_r1` 覆盖为：`</think>` 出现前都是 `reasoning` |

Table: `deepseek_r1` 推理解析器的流式切分

（本步只来了一个 `<think>` 或 `</think>` token 时什么都不发——标记本身不进任何字段。）

最后一行的覆盖是因为：DeepSeek-R1-Distill 系列的模板在助手轮开头就写了 `<｜Assistant｜><think>\n`，`<think>` 在 **prompt** 里，输出里只会出现 `</think>`。所以推理解析还要**看 prompt**。`is_reasoning_end(prompt_token_ids)` 从 prompt 末尾往前扫，先遇到 `<think>` 返回假、先遇到 `</think>` 返回真。`parse_delta()` 第一次调用时用它初始化 `reasoning_ended`；`_create_chat_completion()` 在提交请求前也算一次，经 `engine_client.generate(..., reasoning_ended=...)` → `AsyncLLM.add_request()` 写到 `EngineCoreRequest` 上，EngineCore 拿到的初值和 API Server 一致。两个例子：

1. **DeepSeek-R1-Distill**：prompt 以 `<think>\n` 结尾 → 推理未结束。API Server 把输出前段放进 `reasoning`；EngineCore 里 `should_fill_bitmask()`（[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html#5-reasoning-模式下的跳过)） 返回假，结构化输出等 `</think>` 出现才开始约束。
2. **Qwen3 关思考**：`chat_template_kwargs={"enable_thinking": false}` 时模板在助手轮开头写上 `<think>\n\n</think>\n\n`（[第二章第 5 节](#5-模板与模型不配时会怎样)讲过这个开关怎么进模板）→ 往前扫先遇到 `</think>` → 推理已结束。输出全部进 `content`，结构化输出从第一个 token 起生效。另外，请求设了 `include_reasoning=false` 时，API Server 直接传 `reasoning_ended=True`：既然不要推理内容，约束也就从第一个 token 开始。

**同一个参数，两个进程各一个实例。** `--reasoning-parser` 的值经 `EngineArgs` 写进 `StructuredOutputsConfig.reasoning_parser`，API Server 的 `OnlineRenderer` / `OpenAIServingChat` 和 EngineCore 的 `StructuredOutputManager` 读的是同一个字段。EngineCore 只存类（`reasoner_cls`），按请求懒构造实例，构造参数是 API Server 随请求带过来的 `reasoning_parser_kwargs`（里面是这个请求的 `chat_template_kwargs`），所以两边对"思考开没开"的理解一致。两份实例各自看同一串 token：EngineCore 那份决定这一步**加不加掩码**，API Server 这份决定这段文本**进哪个字段**。[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html#5-reasoning-模式下的跳过)讲的是前者，这里是后者；它们用同一个 `is_reasoning_end_streaming()` 判断边界，所以掩码生效的位置和 `content` 开始的位置是同一个 token。

### 4. tool parser：从模型的调用格式里抠出函数调用

`ToolParser`（`vllm/tool_parsers/abstract_tool_parser.py`）有三个方法：`adjust_request()` 在请求进引擎前改写它（第 6 节），`extract_tool_calls()` 解析完整输出（非流式），`extract_tool_calls_streaming()` 解析增量（流式，靠实例上的 `prev_tool_call_arr`、`streamed_args_for_tool` 记住已经发了什么）。v0.27.1 在 `vllm/tool_parsers/__init__.py` 里懒注册了 45 个名字，每个名字对应一种模型的调用格式，例如：

| `--tool-call-parser` | 它认的格式 | 适用（举例） |
|---|---|---|
| `hermes` | `<tool_call>` 包一个 `{"name": …, "arguments": …}` JSON，可多个 | Hermes 2 Pro；Qwen2.5、Qwen3 的官方模板教的就是这种格式 |
| `llama3_json` / `llama4_json` | 可选的 <code>&lt;&#124;python_tag&#124;&gt;</code> 后接一个或多个 `{"name": …, "parameters"/"arguments": …}` JSON | Llama 3.1 / 3.2 / 4，配 `examples/` 里对应的模板 |
| `pythonic` / `llama4_pythonic` | 一个 Python 风格的调用列表 `[f(a=1), g(b=2)]` | Llama 3.2 / 4 的 pythonic 模板 |
| `mistral`、`deepseek_v3`、`deepseek_v31`、`qwen3_coder`、`qwen3_xml`、`kimi_k2`、`glm45`、`openai` …… | 各自模型的专有标记或 XML 格式 | 对应的模型家族 |

Table: 几个常用工具解析器与它们认的格式

**解析器必须和模板配对**：它认的是模板在 prompt 里教给模型的那种格式（[第二章第 4 节](#4-实例两轮对话加一个工具渲染出来是什么)的例子里，Qwen2.5 的模板写明了用 `<tool_call>` 包 JSON）。

`hermes`（`Hermes2ProToolParser`）的非流式解析很直接：用正则 `<tool_call>(.*?)</tool_call>|<tool_call>(.*)` 找出每段，`json.loads`，把 `arguments` 再 `json.dumps(ensure_ascii=False)` 成字符串（OpenAI 协议里它是字符串），第一个 `<tool_call>` 之前的文本作为 `content`。它的失败方式是：**任何一段 JSON 解析失败，整段输出原样作为 `content` 返回，`tool_calls` 为空**——不报错、HTTP 200。模型少写一个引号、或者干脆没包 `<tool_call>`，客户端看到的就是"模型回了一段 JSON 文本"。这是 `tool_choice="auto"` 不加约束时的常态风险，第 6 节说怎么用约束解码堵上。

### 5. 实例：流式输出一个工具调用

接[第二章第 4 节](#4-实例两轮对话加一个工具渲染出来是什么)的请求：Qwen2.5-7B-Instruct，服务端开了 `--enable-auto-tool-choice --tool-call-parser hermes`，请求加 `"stream": true`，`tool_choice` 缺省为 `auto`，没有推理解析器。假设模型对"那广州呢？"按模板教的格式回答：

```text title="模型这一轮的输出（共 20 个 token）"
<tool_call>
{"name": "get_weather", "arguments": {"city": "广州"}}
</tool_call><|im_end|>
```

不开投机解码，每步一个 token。`Hermes2ProToolParser.extract_tool_calls_streaming()` 每次都**重新扫描累计文本**：找出 `<tool_call>` 之后的 JSON 片段，名字完整了就发名字，参数文本比上次发的长就发多出来的那截。逐步看（第 3 列是 `<tool_call>` 之后、去掉首尾空白的部分）：

| 步 | 新 token（id） | 解析器看到的 JSON 片段 | 本步发出的 delta |
|---:|---|---|---|
| 1 | `<tool_call>`（151657） | 空 | 无 |
| 2–8 | `\n` `{"` `name` `":` <code>&#32;&quot;</code> `get` `_weather` | `{"name": "get_weather` | 无：名字的右引号还没到 |
| 9 | `",`（497） | `{"name": "get_weather",` | `tool_calls[0]`：`id`、`type: "function"`、`function.name: "get_weather"` |
| 10–12 | <code>&#32;&quot;</code> `arguments` `":` | `…, "arguments":` | 无：`arguments` 后面还没有值 |
| 13 | <code>&#32;{&quot;</code>（5212） | `…, "arguments": {"` | `function.arguments: "{\""` |
| 14 | `city`（8926） | `… {"city` | `function.arguments: "city"` |
| 15 | `":`（788） | `… {"city":` | `function.arguments: "\":"` |
| 16 | <code>&#32;&quot;</code>（330） | `… {"city": "` | `function.arguments: " \""` |
| 17 | `广州`（101980） | `… {"city": "广州` | `function.arguments: "广州"` |
| 18 | `"}}\n`（95642） | `{"name": "get_weather", "arguments": {"city": "广州"}}`，已是完整 JSON | `function.arguments: "\"}"` |
| 19 | `</tool_call>`（151658） | 同上 | 无 |
| 20 | <code>&lt;&#124;im_end&#124;&gt;</code>（151645） | 同上；停止 token 不进文本 | 空 delta，`finish_reason: "tool_calls"` |

Table: 一个 hermes 工具调用的流式解析过程

客户端收到的 SSE 依次是：一块 `{"role": "assistant", "content": ""}`（每个流的第一块），第 9 步一块带函数名和调用 id（`chatcmpl-tool-` 加随机串，`make_tool_call_id()`），第 13–18 步六块参数片段，第 20 步一块结束。把六段 `arguments` 拼起来是 `{"city": "广州"}`。

**说明**：

1. **名字整块发，参数按文本差分发。** 名字要等右引号出现（正则 `"name"\s*:\s*"([^"]+)"` 匹配上）才发，保证客户端拿到的名字完整；参数则不等 JSON 完整，`_compute_args_diff()` 把这次的参数文本减去上次已发的部分直接发出——客户端必须自己拼接，拼完才是合法 JSON。
2. **第 18 步的 token 跨了三层。** `"}}\n` 一个 token 同时收尾了参数对象、外层对象和换行。在 JSON 完整之前，解析器分不清最后一个 `}` 属于谁；这一步累计片段能被 `json.loads` 解析了，`_extract_tool_args()` 才剥掉外层的 `}`，只发出 `"}`。
3. **停止 token 不出现在任何字段里。** `<|im_end|>` 是停止集合里的 token，detokenizer 不把它写进文本，第 20 步的 `delta_text` 为空；`parse_delta(finished=True)` 收尾后没有新内容，服务端仍发一块空 delta 带上 `finish_reason`。流里出现过工具调用、且不是点名函数，`finish_reason` 就从 `stop` 改写成 `tool_calls`（点名函数时按 OpenAI 的约定保持 `stop`）。
4. **`<tool_call>` 是普通 token，所以 `skip_special_tokens` 无所谓。** 在把这两个标记设成特殊 token 的模型上，默认的 `skip_special_tokens=true` 会在 detokenize 时把它们删掉，解析器就永远看不到调用的开头——这是 `Hermes2ProToolParser.adjust_request()` 在请求带工具时把它改成 `false` 的原因。
5. **每个 delta 都重扫全文。** 第 3 列每一步都是从头切出来的，一个调用的解析成本随输出长度平方增长；参数里是一大段代码时，这部分 CPU 花在 API Server 上。

如果模型先说一句话再调工具（"我查一下。<tool_call>…"），`_extract_content()` 把 `<tool_call>` 之前的文本作为 `content` 先发出去，同时扣住累计文本末尾可能是 `<tool_call>` 开头的那一截（`partial_tag_overlap()`），避免把半个标记当成正文发给客户端。非流式请求没有这些中间状态：生成结束后 `Parser.parse()` 对全文先 `extract_reasoning()`、再走第 4 节的 `extract_tool_calls()`，一次得到三个字段。

### 6. 和结构化输出的关系：约束在前，解析在后

第 4 节的失败方式（JSON 写坏了就退回 `content`）说明：`tool_choice="auto"` 下模型用不用工具、格式对不对，全靠模型自己；解析器只是事后去抠。要让格式有保证，就得在**采样时**约束它——这正是[《输出在变》第三章](/output-changes-sampling-and-structured-output.html#三输出约束把-grammar-变成每步一张掩码)的结构化输出。二者的分工是：约束由 API Server 在请求**进引擎前**写进 `SamplingParams.structured_outputs`，之后走那一章的路：编译 grammar、每步填 bitmask；解析仍在输出侧照常进行，只是这时输入的文本已经保证合法。

写约束的是 `Parser.adjust_request()`，它在[第二章第 2 节](#2-渲染流水线从-http-请求到-enginecorerequest)的第 6 步、`to_sampling_params()` 之前运行。v0.27.1 有两种写法：

1. **structural tag（模型原生格式）。** 工具解析器声明了 `structural_tag_model`（`hermes`、`llama3_json` 等都有），并且环境变量 `VLLM_ENFORCE_STRICT_TOOL_CALLING` 为真（默认）时，`DelegatingParser._apply_structural_tag()` 调 `ToolParser.get_structural_tag()`（`vllm/tool_parsers/structural_tag_registry.py`）生成一个 xgrammar structural tag，写成 `StructuredOutputsParams(structural_tag=…)`。对 `hermes`，每个工具一条规则：以 `<tool_call>\n{"name": "<函数名>", "arguments": ` 开头，中间按这个函数的参数 schema 约束，以 `}\n</tool_call>` 结尾。约束的就是模板教的格式。
2. **JSON schema（通用格式）。** 解析器没有 `structural_tag_model`，或者把那个环境变量设成 0 时，`ToolParser.adjust_request()` 用 `get_json_schema_from_tools()` 生成 schema：`required` 是"至少一个元素的数组，每个元素是某个工具的 `{name, parameters}`"，点名函数直接是那个函数的参数 schema。模型被逼着输出一个 JSON 数组，而不是模板教的 `<tool_call>` 格式；`ToolParser.supports_required_and_named` 为真的解析器才走这条，解析时用 `TypeAdapter(list[FunctionDefinition])` 直接读这个数组。

以 `hermes` 和默认环境变量为例，四种 `tool_choice` 落到两层上是：

| `tool_choice` | 采样时（EngineCore） | 解析时（API Server） | `finish_reason` |
|---|---|---|---|
| `none` | 不约束；开了 `--exclude-tools-when-tool-choice-none` 时 prompt 里连工具定义都没有 | 不解析工具，全部是 `content` | `stop` |
| `auto`，没有工具标 `strict: true` | 不约束，模型自由生成 | `extract_tool_calls(_streaming)()` 事后抠；格式坏了退回 `content` | 有调用时 `tool_calls` |
| `auto`，有工具标 `strict: true` | structural tag，`<tool_call>` 触发：之前自由写文字，一旦写出 `<tool_call>`，后面必须是合法的调用 | 同上，但调用部分已保证合法 | 有调用时 `tool_calls` |
| `required` | structural tag，至少一个调用 | 同一个 `hermes` 解析器（它的 `supports_required_and_named` 为假，按 `auto` 的路径解析） | `tool_calls` |
| 点名函数 | structural tag，恰好一个调用（`stop_after_first`） | 同上 | `stop` |

Table: `hermes` 下 `tool_choice` 在采样与解析两层的行为

几点联系：

1. **约束有代价，解析没有。** 一旦写成 structural tag，这个请求就付[《输出在变》第三章第 6 节](/output-changes-sampling-and-structured-output.html#6-代价)那张表里的全部成本：进引擎先编译 grammar（TTFT 上多一段）、每步在调度器进程填 bitmask。`auto` 不标 `strict` 时不付这笔钱，代价是第 4 节的格式风险。
2. **约束和推理同用一个边界。** 推理模型配了 `--reasoning-parser` 时，[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html#5-reasoning-模式下的跳过)的规则同样作用在工具约束上：`</think>` 之前不加掩码，之后才按 structural tag 约束；而本章第 2 节的阶段切换让工具解析也从 `</think>` 之后开始。两边都由第 3 节那个 `is_reasoning_end_streaming()` 定位，所以约束开始的位置和解析开始的位置是同一个 token。
3. **请求里已有 structural tag 时不覆盖。** `ToolParser.adjust_request()` 发现 `structured_outputs.structural_tag` 已经设置，就原样返回请求；`response_format` 则会在写入工具约束时被清掉——同一个请求不能既要工具调用、又要另一份 JSON schema（`check_structured_outputs_count()` 在请求校验时就拒绝这种组合）。

<details markdown="1">
<summary><b>📂 本章源码导航</b></summary>

| 想看什么 | 从哪开始 |
|---|---|
| 解析器的组装 | `vllm/parser/parser_manager.py` → `ParserManager.get_parser()` / `get_tool_parser()` / `get_reasoning_parser()` |
| **统一解析入口** | `vllm/parser/abstract_parser.py` → `Parser`、`DelegatingParser.parse()` / `parse_delta()` / `adjust_request()` / `_apply_structural_tag()` / `_extract_tool_calls()` / `finalize_generation()`、`StreamState` |
| 调用处 | `vllm/entrypoints/openai/chat_completion/serving.py` → `OpenAIServingChat._create_chat_completion()`（`reasoning_ended` 的计算）、`chat_completion_stream_generator()`、`chat_completion_full_generator()` |
| API Server 进程里的协程 | `vllm/v1/engine/async_llm.py` → `AsyncLLM.generate()`、`add_request()`、`_run_output_handler()`（`output_handler()`）；`vllm/v1/engine/output_processor.py` → `RequestOutputCollector`；`vllm/v1/engine/core_client.py` → `AsyncMPClient.add_request_async()` / `get_output_async()`；分块大小 `vllm/envs.py` → `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` |
| detokenize 与停止 | `vllm/v1/engine/output_processor.py` → `OutputProcessor.process_outputs()`；`vllm/v1/engine/detokenizer.py` → `IncrementalDetokenizer`、`BaseIncrementalDetokenizer.update()` |
| **推理解析器** | `vllm/reasoning/abs_reasoning_parsers.py` → `ReasoningParser`、`ReasoningParserManager`；`vllm/reasoning/basic_parsers.py` → `BaseThinkingReasoningParser`；`vllm/reasoning/deepseek_r1_reasoning_parser.py`；注册表 `vllm/reasoning/__init__.py` |
| EngineCore 侧的推理边界 | `vllm/v1/structured_output/__init__.py` → `StructuredOutputManager._get_reasoner()` / `should_fill_bitmask()`；`vllm/v1/engine/async_llm.py` → `AsyncLLM.add_request()`（`reasoning_ended`、`reasoning_parser_kwargs`）；`vllm/engine/arg_utils.py`（`reasoning_parser` 写进 `StructuredOutputsConfig`） |
| **工具解析器** | `vllm/tool_parsers/abstract_tool_parser.py` → `ToolParser`、`ToolParserManager`；`vllm/tool_parsers/hermes_tool_parser.py` → `Hermes2ProToolParser`；`vllm/tool_parsers/llama_tool_parser.py`；注册表 `vllm/tool_parsers/__init__.py` |
| 工具约束 | `vllm/tool_parsers/structural_tag_registry.py` → `get_model_structural_tag()`、`get_hermes_structural_tag()`；`vllm/tool_parsers/utils.py` → `get_json_schema_from_tools()`、`partial_tag_overlap()`；`vllm/envs.py` → `VLLM_ENFORCE_STRICT_TOOL_CALLING` |
| 响应字段 | `vllm/entrypoints/openai/engine/protocol.py` → `DeltaMessage`；`vllm/entrypoints/openai/chat_completion/protocol.py` → `ChatMessage`（`reasoning`） |

Table: 输出解析源码导航

</details>

## 四、本文小结

- **进**：每个 chat 请求的对话、工具定义、`tool_choice` 和模板开关都要在 API Server 进程里被渲染成一串 token id：`OnlineRenderer.render_chat()` 校验，`parse_chat_messages()` 整理消息、收走图片留下占位，`safe_apply_chat_template()` 用四级优先级选出的 Jinja 模板渲染文本，分词后多模态处理器把一个占位展开成 N 个，`InputProcessor` 组装 `EngineCoreRequest` 并把 `generation_config` 的结束 token 并进停止集合。引擎侧只看到 `prompt_token_ids`。
- **模板就是模型的训练格式**。Qwen2.5-7B-Instruct 的例子里工具定义占 132 / 232 个 token、渲染在 system 段最前面，所以工具列表逐字相同的请求才共享前缀；`<tool_call>` 是普通 token 而轮次标记是特殊 token。模板配错的故障都不报错：工具段没渲染（工具从不被调用）、轮次标记不是这个模型的（答非所问或停不下来）、漏了助手轮开头、思考开关被静默过滤、工具格式与 `--tool-call-parser` 不配——用 `POST /tokenize` 看渲染结果排查。
- **出**：采出的 token 在 API Server 进程里被切成响应字段：`IncrementalDetokenizer` 增量还原文本（停止 token 不进文本），`ParserManager` 把 `--reasoning-parser` 与 `--tool-call-parser`（须同时开 `--enable-auto-tool-choice`）选出的两个类拼成一个 `DelegatingParser`，流式下先推理阶段、`</think>` 之后再工具阶段。推理边界按 token id 判断，初值由 API Server 从 prompt 末尾算出、随请求带给 EngineCore，所以掩码开始的位置和 `content` 开始的位置是同一个 token。`hermes` 流式解析每步重扫全文：函数名整块发、参数按文本差分发；JSON 写坏时整段退回 `content`。`tool_choice` 为 `required`、点名函数或工具标了 `strict` 时，`adjust_request()` 在进引擎前把它写成 structural tag，于是格式由[约束解码](/output-changes-sampling-and-structured-output.html#三输出约束把-grammar-变成每步一张掩码)保证，解析照常进行。

## 五、自测

1. 同一个 Qwen2.5-7B-Instruct 服务，一批请求 `tools` 完全相同，另一批每个请求把工具顺序随机打乱。两批的 prefix cache 命中有什么区别？如果服务端用 `--chat-template` 换成一份不含 `tools` 分支的 ChatML 模板，带工具的请求会得到什么响应？

   <details markdown="1"><summary>答案</summary>

   第一批共享 system 段里那 132 个 token 的工具定义，前缀能命中；第二批工具段的 token 各不相同，块哈希从工具段开始就对不上，后面整段对话都要重算。换成不含 `tools` 分支的模板后，工具定义根本不进 prompt：请求照常返回 200，模型按普通问答作答，`tool_calls` 为空——用 `POST /tokenize` 看渲染结果就能发现工具段不见了。

   </details>

2. 一个 Qwen2.5-7B-Instruct 服务开了 `--enable-auto-tool-choice --tool-call-parser hermes`。客户端偶尔收到 `tool_calls` 为空、`content` 却是一段像调用的 JSON 文本，为什么？怎么让格式有保证，代价落在哪里？

   <details markdown="1"><summary>答案</summary>

   `tool_choice="auto"` 且没有工具标 `strict: true` 时采样不受约束，`hermes` 只是事后用正则和 `json.loads` 去抠；模型没包 `<tool_call>` 或 JSON 写坏，整段就原样退回 `content`。给工具标 `strict: true`（或用 `required` / 点名函数），`adjust_request()` 会写入 structural tag，`<tool_call>` 之后的内容按参数 schema 约束解码；代价和结构化输出相同：进引擎先编译 grammar（加在 TTFT 上），每步在调度器进程填 bitmask。

   </details>

3. 上面第三章的例子里，引擎第 9 步才让客户端收到函数名，第 2–8 步为什么什么都不发？第 13–18 步的六段参数，单独拿出任意一段是合法 JSON 吗？

   <details markdown="1"><summary>答案</summary>

   名字要等右引号到了才发，否则客户端可能拿到 `get` 这样的半个名字。不是：六段是文本差分，拼起来才是 `{"city": "广州"}`，客户端要自己累加。

   </details>

4. DeepSeek-R1-Distill 的输出里只有 `</think>`、没有 `<think>`，推理解析器怎么知道开头那段是推理？

   <details markdown="1"><summary>答案</summary>

   看 prompt：它的模板在助手轮开头就写了 `<think>\n`。`is_reasoning_end(prompt_token_ids)` 从 prompt 末尾往前扫，先遇到 `<think>`，判定推理未结束，于是 `</think>` 之前都进 `reasoning`。

   </details>

[^q0]: 全在 API Server 进程里，分七步：`OnlineRenderer.render_chat()` 校验 `tool_choice` 与启动参数、把 `tools` 转成 dict；`parse_chat_messages()` 把消息整理成模板认识的形式，图片收进 `mm_data` 并留下占位，历史 `tool_calls` 的 `arguments` 从字符串解析成 dict；`safe_apply_chat_template()` 按 `--chat-template` → processor 模板（仅无 `tools` 时）→ `tokenizer_config.json` → 兜底文件的顺序选模板，渲染出文本；分词（`add_special_tokens` 默认关）；多模态处理器把一个占位展开成 N 个；`Parser.adjust_request()` 按 `tool_choice` 改写请求；最后 `InputProcessor.process_inputs()` 组装 `EngineCoreRequest`，并把 `generation_config` 的结束 token 并进停止集合。详见[第二章第 2 节](#2-渲染流水线从-http-请求到-enginecorerequest)、[第 3 节](#3-chat-template-从哪来content-format-与图片占位)。
[^q1]: 几乎都不报错，只是输出不对：模板不渲染工具时模型不知道有工具，响应 200 但 `tool_calls` 为空；轮次标记不是这个模型的（如 Qwen2.5 上套 Llama 3 模板，`<|eot_id|>` 被切成 7 个普通 token），模型答非所问或停不下来；结束一轮的 token 不在停止集合里也停不下来；`add_generation_prompt=false` 时模型可能替用户接着说；模板不认的 `chat_template_kwargs` 被静默过滤；工具格式和 `--tool-call-parser` 不配时，调用要么让每个请求失败、要么作为普通 `content` 返回。详见[第二章第 4 节](#4-实例两轮对话加一个工具渲染出来是什么)、[第 5 节](#5-模板与模型不配时会怎样)。
[^q2]: 在 API Server 进程里，分两段：`OutputProcessor` 里的 `IncrementalDetokenizer` 把新 token id 增量还原成文本（停止 token 不进文本，`skip_special_tokens` 决定特殊 token 删不删）；`ParserManager` 按 `--reasoning-parser`、`--tool-call-parser`（须同时开 `--enable-auto-tool-choice`）组装的 `DelegatingParser` 再把文本切开——推理阶段由 `ReasoningParser` 按 token id 找 `</think>`，把之前的放进 `reasoning`；之后的文本交给 `ToolParser`，如 `hermes` 从 `<tool_call>` 里抠出函数名和参数，其余作为 `content`。流式下每个 delta 调一次 `parse_delta()`，函数名整块发、参数按文本差分发；非流式结束后调一次 `parse()`。详见[第三章第 2 节](#2-一个-delta-怎么流过解析器)、[第 5 节](#5-实例流式输出一个工具调用)。
[^q3]: 约束在前、解析在后。`tool_choice` 为 `required`、点名函数，或 `auto` 下有工具标 `strict: true` 时，`Parser.adjust_request()` 在请求进引擎前把它写成 `structured_outputs`（`hermes` 等解析器用模型原生格式的 structural tag，其余用工具参数的 JSON schema），之后走结构化输出的 grammar 编译与 bitmask，付同样的 TTFT 和 CPU 成本；不加约束的 `auto` 全靠模型自觉，格式坏了解析器退回 `content`。推理模式下两边共用一个边界：同一个 `--reasoning-parser` 在 API Server 和 EngineCore 各有一个实例，`</think>` 之前既不加掩码也不解析工具。详见[第三章第 3 节](#3-reasoning-parser按-token-id-找结束标记)、[第 6 节](#6-和结构化输出的关系约束在前解析在后)。
