---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（08）：从 token 到响应：流式还原与工具调用解析
date: 2026-07-22 12:00:00
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2026-12-24
---

> **更新 @2026-12-24**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.27.1（2026-08-11）发布于本文日期之后。

> **NOTE** 本文基于 vLLM v0.27.1（tag `6e448d0`, 2026-08-11）源码剖析。文中文件路径、类名和函数名均以该版本为准；vLLM 迭代很快，阅读时请以你手上的版本对照。

一步算完，引擎给每个请求吐出一个新 token（开投机解码时可能是好几个）。客户端要的却不是 token：OpenAI 协议里一条 assistant 消息有 `content` 和 `tool_calls` 两个字段，vLLM 再加一个 `reasoning`（推理模型的思考过程；旧名 `reasoning_content`，v0.27.1 的响应里叫 `reasoning`）。同一串 token 要边生成边切成这几段。

这一步在 API Server 进程里完成，不改变任何 token，却是线上「`tool_calls` 是空的」「客户端收到半截 JSON」最常出事的地方。它是[《从 messages 到 token》](/messages-to-tokens-chat-template.html)的反方向：那一篇的模板教模型用什么格式调用工具，这一篇的解析器就得认什么格式。

> **采出来的 token 是怎么变成 `content`、`reasoning` 和 `tool_calls` 的？[^q0] 这和结构化输出是什么关系？[^q1]**

## 一、总览：从一个新 token 到一段响应

### 1. 本篇的主线：还原文本、切出推理、抠出工具调用

例子接着[《从 messages 到 token》](/messages-to-tokens-chat-template.html#五实例两轮对话加一个工具渲染出来是什么)往下走：Qwen2.5-7B-Instruct 带一个 `get_weather` 工具，232 个 token 的 prompt 问「那广州呢？」，模型回了 20 个 token，内容是一次工具调用。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：引擎每步吐出的 token 怎样变成客户端收到的字段
flowchart TB
    ENG["<b>EngineCore 进程</b><br/>每步一个新 token id，共 20 个"]
    C2["<b>解析在哪个进程里跑（第二章）</b><br/>• 全局一个协程还原文本、检查停止条件<br/>• 每个请求一个协程做解析、写回客户端"]
    C3["<b>一个 delta 怎么流过解析器（第三章）</b><br/>• 先推理阶段，再工具阶段"]
    C4["<b>reasoning parser（第四章）</b><br/>• 按 token id 找结束标记<br/>• 之前的进 reasoning"]
    C5["<b>tool parser（第五章）</b><br/>• 认模板教的那种格式<br/>• 抠出函数名和参数"]
    C6["<b>实例（第六章）</b><br/>• 20 个 token → 一个函数名加 6 段参数"]
    C7["<b>和结构化输出的关系（第七章）</b><br/>• 约束在采样时，解析在采样后<br/>• 要格式有保证，就要约束"]
    ENG -- "ZMQ" --> C2 --> C3
    C3 -- "推理没结束" --> C4
    C3 -- "推理已结束" --> C5
    C4 -- "结束标记之后的文本" --> C5
    C5 --> C6
    C5 -- "格式写坏了怎么办" --> C7
    classDef io fill:#eef5ff,stroke:#5880b4;
    classDef eng fill:#f5f5f5,stroke:#616161;
    class C2,C3,C4,C5,C6,C7 io;
    class ENG eng;
```

**说明**：

- **还原和解析是两件事**：先把 token id 还原成文本，再把文本切到对应字段；
- **推理和工具有先后**：模型在思考里写的 `<tool_call>` 不算调用，所以要等推理结束才开始找工具调用；
- **解析器只能事后去抠**：模型把格式写坏了，它也救不回来。要保证格式，得在采样时就加约束。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 解析在哪个进程里跑 | 两类协程的分工<br/>打开解析的参数 |
| 三 | 一个 delta 怎么流过解析器 | 推理阶段与工具阶段 |
| 四 | reasoning parser | 按 token id 找结束标记<br/>为什么还要看 prompt |
| 五 | tool parser | 常用解析器与它们认的格式<br/>格式写坏时的表现 |
| 六 | 实例 | 流式输出一个工具调用，逐步看 20 个 token |
| 七 | 和结构化输出的关系 | 不同 `tool_choice` 在采样与解析两层的行为 |
| 八 | 本文小结 |  |
| 九 | 自测 | 3 道题 |

Table: 本文的章节安排

## 二、解析在哪个进程里跑，由哪些参数打开

解析发生在 **API Server 进程**，不在 EngineCore 里（进程划分见[《鸟瞰 vLLM》的进程视图](/vllm-request-lifecycle-overview.html#三进程视图谁在什么进程里如何交互)）。EngineCore 每步把各请求的新 token id 经 `EngineCoreOutputs` 发回；API Server 的 `OutputProcessor`（`vllm/v1/engine/output_processor.py`）为每个请求维护一个 `IncrementalDetokenizer`（`vllm/v1/engine/detokenizer.py`），增量地把 token id 还原成文本、检查 `stop` 字符串，因停止 token 结束时把这个 token 留在 `token_ids` 里、但不写进文本；`skip_special_tokens`（默认 `true`）决定特殊 token 的文本删不删。`OpenAIServingChat` 拿到这一步的 `delta_text` 和 `delta_token_ids` 后交给解析器：流式请求每个 delta 调一次 `Parser.parse_delta()`（在 `chat_completion_stream_generator()` 里），非流式请求在生成结束后对全文调一次 `Parser.parse()`（在 `chat_completion_full_generator()` 里）。

这几样东西挂在 API Server 进程里两类常驻的 asyncio 协程上：

1. **每个请求一个 `AsyncLLM.generate()`。** 它先 `add_request()`：`InputProcessor.process_inputs()` 构造 `EngineCoreRequest`（[《从 messages 到 token》](/messages-to-tokens-chat-template.html#三渲染流水线从-http-请求到-enginecorerequest)的渲染流水线），`AsyncMPClient.add_request_async()` 经 ZMQ 发给 EngineCore；然后在这个请求自己的 `RequestOutputCollector` 上 `await`，取到一个 `RequestOutput` 就交给上层 `OpenAIServingChat` 的生成器解析、写成 SSE。客户端断开时这个协程被取消，`generate()` 随即 `abort` 掉请求。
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
| `--reasoning-parser <名字>` | 选推理解析器；`EngineArgs` 把同一个值写进 `StructuredOutputsConfig.reasoning_parser`，EngineCore 也用它（第四章） | 空：不切分推理 |
| `--enable-auto-tool-choice` | 打开工具解析；不开时 `ParserManager.get_tool_parser()` 直接返回 `None`，只配 `--tool-call-parser` 不起作用 | 关 |
| `--tool-call-parser <名字>` | 选工具解析器；开了上一项却没配它，启动时报错 | 无 |
| `--tool-parser-plugin` / `--reasoning-parser-plugin` | 从一个 Python 文件注册自定义解析器 | 空 |
| 请求字段 `include_reasoning` | `false` 时丢弃 `reasoning`，流式下连 logprobs、token id 也不发（防止从里面还原出推理内容） | `true` |
| 请求字段 `skip_special_tokens` | detokenize 时是否删掉特殊 token；`hermes` 解析器在请求带工具时把它改成 `false` | `true` |

Table: 打开输出解析的参数

解析器名字写错，启动时就报 `TypeError`（"has not been registered"）；名字对、却和模型的 tokenizer 不配，要到请求来时才暴露：`BaseThinkingReasoningParser` 在构造时到词表里找 `<think>` / `</think>`，找不到抛 `RuntimeError`（Qwen2.5-7B-Instruct 的词表里没有 `<think>`，它会被切成 `[13708, 766, 29]` 三个普通 token）；`llama3_json` 的工具解析器同样在构造时找 `<|python_tag|>`。实例是每个请求构造的，所以这类错误表现为每个 chat 请求都失败。

成本上，解析是 API Server 进程里的纯 Python：每个请求每个 delta 跑一遍。它和采样、结构化输出的 bitmask 都不在一个进程，不占 EngineCore 的调度循环，但会占 API Server 的 CPU——大量流式请求同时调工具时，加 `--api-server-count` 摊开的正是这一段。

## 三、一个 delta 怎么流过解析器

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

## 四、reasoning parser：按 token id 找结束标记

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
2. **Qwen3 关思考**：`chat_template_kwargs={"enable_thinking": false}` 时模板在助手轮开头写上 `<think>\n\n</think>\n\n`（[《从 messages 到 token》第六章](/messages-to-tokens-chat-template.html#六模板与模型不配时会怎样)讲过这个开关怎么进模板）→ 往前扫先遇到 `</think>` → 推理已结束。输出全部进 `content`，结构化输出从第一个 token 起生效。另外，请求设了 `include_reasoning=false` 时，API Server 直接传 `reasoning_ended=True`：既然不要推理内容，约束也就从第一个 token 开始。

**同一个参数，两个进程各一个实例。** `--reasoning-parser` 的值经 `EngineArgs` 写进 `StructuredOutputsConfig.reasoning_parser`，API Server 的 `OnlineRenderer` / `OpenAIServingChat` 和 EngineCore 的 `StructuredOutputManager` 读的是同一个字段。EngineCore 只存类（`reasoner_cls`），按请求懒构造实例，构造参数是 API Server 随请求带过来的 `reasoning_parser_kwargs`（里面是这个请求的 `chat_template_kwargs`），所以两边对"思考开没开"的理解一致。两份实例各自看同一串 token：EngineCore 那份决定这一步**加不加掩码**，API Server 这份决定这段文本**进哪个字段**。[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html#5-reasoning-模式下的跳过)讲的是前者，这里是后者；它们用同一个 `is_reasoning_end_streaming()` 判断边界，所以掩码生效的位置和 `content` 开始的位置是同一个 token。

## 五、tool parser：从模型的调用格式里抠出函数调用

`ToolParser`（`vllm/tool_parsers/abstract_tool_parser.py`）有三个方法：`adjust_request()` 在请求进引擎前改写它（第七章），`extract_tool_calls()` 解析完整输出（非流式），`extract_tool_calls_streaming()` 解析增量（流式，靠实例上的 `prev_tool_call_arr`、`streamed_args_for_tool` 记住已经发了什么）。v0.27.1 在 `vllm/tool_parsers/__init__.py` 里懒注册了 45 个名字，每个名字对应一种模型的调用格式，例如：

| `--tool-call-parser` | 它认的格式 | 适用（举例） |
|---|---|---|
| `hermes` | `<tool_call>` 包一个 `{"name": …, "arguments": …}` JSON，可多个 | Hermes 2 Pro；Qwen2.5、Qwen3 的官方模板教的就是这种格式 |
| `llama3_json` / `llama4_json` | 可选的 <code>&lt;&#124;python_tag&#124;&gt;</code> 后接一个或多个 `{"name": …, "parameters"/"arguments": …}` JSON | Llama 3.1 / 3.2 / 4，配 `examples/` 里对应的模板 |
| `pythonic` / `llama4_pythonic` | 一个 Python 风格的调用列表 `[f(a=1), g(b=2)]` | Llama 3.2 / 4 的 pythonic 模板 |
| `mistral`、`deepseek_v3`、`deepseek_v31`、`qwen3_coder`、`qwen3_xml`、`kimi_k2`、`glm45`、`openai` …… | 各自模型的专有标记或 XML 格式 | 对应的模型家族 |

Table: 几个常用工具解析器与它们认的格式

**解析器必须和模板配对**：它认的是模板在 prompt 里教给模型的那种格式（[《从 messages 到 token》第五章](/messages-to-tokens-chat-template.html#五实例两轮对话加一个工具渲染出来是什么)的例子里，Qwen2.5 的模板写明了用 `<tool_call>` 包 JSON）。

`hermes`（`Hermes2ProToolParser`）的非流式解析很直接：用正则 `<tool_call>(.*?)</tool_call>|<tool_call>(.*)` 找出每段，`json.loads`，把 `arguments` 再 `json.dumps(ensure_ascii=False)` 成字符串（OpenAI 协议里它是字符串），第一个 `<tool_call>` 之前的文本作为 `content`。它的失败方式是：**任何一段 JSON 解析失败，整段输出原样作为 `content` 返回，`tool_calls` 为空**——不报错、HTTP 200。模型少写一个引号、或者干脆没包 `<tool_call>`，客户端看到的就是"模型回了一段 JSON 文本"。这是 `tool_choice="auto"` 不加约束时的常态风险，第七章说怎么用约束解码堵上。

## 六、实例：流式输出一个工具调用

接[《从 messages 到 token》第五章](/messages-to-tokens-chat-template.html#五实例两轮对话加一个工具渲染出来是什么)的请求：Qwen2.5-7B-Instruct，服务端开了 `--enable-auto-tool-choice --tool-call-parser hermes`，请求加 `"stream": true`，`tool_choice` 缺省为 `auto`，没有推理解析器。假设模型对"那广州呢？"按模板教的格式回答：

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

如果模型先说一句话再调工具（"我查一下。<tool_call>…"），`_extract_content()` 把 `<tool_call>` 之前的文本作为 `content` 先发出去，同时扣住累计文本末尾可能是 `<tool_call>` 开头的那一截（`partial_tag_overlap()`），避免把半个标记当成正文发给客户端。非流式请求没有这些中间状态：生成结束后 `Parser.parse()` 对全文先 `extract_reasoning()`、再走第五章的 `extract_tool_calls()`，一次得到三个字段。

## 七、和结构化输出的关系：约束在前，解析在后

**结构化输出**是在采样时限制每一步能选哪些 token，让输出一定符合给定的格式，例如一份 JSON schema。它怎样实现、花多少代价，在[《输出在变》](/output-changes-sampling-and-structured-output.html)里讲；这里只看它和解析器怎样分工。

第五章的失败方式（JSON 写坏了就退回 `content`）说明：`tool_choice="auto"` 下模型用不用工具、格式对不对，全靠模型自己；解析器只是事后去抠。要让格式有保证，就得在**采样时**约束它——这就是结构化输出。二者的分工是：约束由 API Server 在请求**进引擎前**写进 `SamplingParams.structured_outputs`，之后走[《输出在变》第三章](/output-changes-sampling-and-structured-output.html#三输出约束把-grammar-变成每步一张掩码)的路：先把格式要求编译成语法（grammar），再在每一步填一张掩码（bitmask），标出哪些 token 不合法；解析仍在输出侧照常进行，只是这时输入的文本已经保证合法。

写约束的是 `Parser.adjust_request()`，它在[《从 messages 到 token》第三章](/messages-to-tokens-chat-template.html#三渲染流水线从-http-请求到-enginecorerequest)的第 6 步、`to_sampling_params()` 之前运行。v0.27.1 有两种写法：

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

1. **约束有代价，解析没有。** 一旦写成 structural tag，这个请求就付[《输出在变》第三章第 6 节](/output-changes-sampling-and-structured-output.html#6-代价)那张表里的全部成本：进引擎先编译 grammar（TTFT 上多一段）、每步在调度器进程填 bitmask。`auto` 不标 `strict` 时不付这笔钱，代价是第五章的格式风险。
2. **约束和推理同用一个边界。** 推理模型配了 `--reasoning-parser` 时，[《输出在变》第三章第 5 节](/output-changes-sampling-and-structured-output.html#5-reasoning-模式下的跳过)的规则同样作用在工具约束上：`</think>` 之前不加掩码，之后才按 structural tag 约束；而第三章的阶段切换让工具解析也从 `</think>` 之后开始。两边都由第四章那个 `is_reasoning_end_streaming()` 定位，所以约束开始的位置和解析开始的位置是同一个 token。
3. **请求里已有 structural tag 时不覆盖。** `ToolParser.adjust_request()` 发现 `structured_outputs.structural_tag` 已经设置，就原样返回请求；`response_format` 则会在写入工具约束时被清掉——同一个请求不能既要工具调用、又要另一份 JSON schema（`check_structured_outputs_count()` 在请求校验时就拒绝这种组合）。

<details markdown="1">
<summary><b>📂 本篇源码导航</b></summary>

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

## 八、本文小结

- **解析**：采出的 token 在 API Server 进程里被切成响应字段：`IncrementalDetokenizer` 增量还原文本（停止 token 不进文本），`ParserManager` 把 `--reasoning-parser` 与 `--tool-call-parser`（须同时开 `--enable-auto-tool-choice`）选出的两个类拼成一个 `DelegatingParser`，流式下先推理阶段、`</think>` 之后再工具阶段。
- **推理边界**：按 token id 判断，初值由 API Server 从 prompt 末尾算出、随请求带给 EngineCore，所以掩码开始的位置和 `content` 开始的位置是同一个 token。
- **工具调用**：`hermes` 流式解析每步重扫全文：函数名整块发、参数按文本差分发；JSON 写坏时整段退回 `content`。
- **格式保证**：`tool_choice` 为 `required`、点名函数或工具标了 `strict` 时，`adjust_request()` 在进引擎前把它写成 structural tag，于是格式由[约束解码](/output-changes-sampling-and-structured-output.html#三输出约束把-grammar-变成每步一张掩码)保证，解析照常进行。

## 九、自测

1. 一个 Qwen2.5-7B-Instruct 服务开了 `--enable-auto-tool-choice --tool-call-parser hermes`。客户端偶尔收到 `tool_calls` 为空、`content` 却是一段像调用的 JSON 文本，为什么？怎么让格式有保证，代价落在哪里？

   <details markdown="1"><summary>答案</summary>

   `tool_choice="auto"` 且没有工具标 `strict: true` 时采样不受约束，`hermes` 只是事后用正则和 `json.loads` 去抠；模型没包 `<tool_call>` 或 JSON 写坏，整段就原样退回 `content`。给工具标 `strict: true`（或用 `required` / 点名函数），`adjust_request()` 会写入 structural tag，`<tool_call>` 之后的内容按参数 schema 约束解码；代价和结构化输出相同：进引擎先编译 grammar（加在 TTFT 上），每步在调度器进程填 bitmask。

   </details>

2. 第六章的例子里，引擎第 9 步才让客户端收到函数名，第 2–8 步为什么什么都不发？第 13–18 步的六段参数，单独拿出任意一段是合法 JSON 吗？

   <details markdown="1"><summary>答案</summary>

   名字要等右引号到了才发，否则客户端可能拿到 `get` 这样的半个名字。不是：六段是文本差分，拼起来才是 `{"city": "广州"}`，客户端要自己累加。

   </details>

3. DeepSeek-R1-Distill 的输出里只有 `</think>`、没有 `<think>`，推理解析器怎么知道开头那段是推理？

   <details markdown="1"><summary>答案</summary>

   看 prompt：它的模板在助手轮开头就写了 `<think>\n`。`is_reasoning_end(prompt_token_ids)` 从 prompt 末尾往前扫，先遇到 `<think>`，判定推理未结束，于是 `</think>` 之前都进 `reasoning`。

   </details>

[^q0]: 在 API Server 进程里，分两段：`OutputProcessor` 里的 `IncrementalDetokenizer` 把新 token id 增量还原成文本（停止 token 不进文本，`skip_special_tokens` 决定特殊 token 删不删）；`ParserManager` 按 `--reasoning-parser`、`--tool-call-parser`（须同时开 `--enable-auto-tool-choice`）组装的 `DelegatingParser` 再把文本切开——推理阶段由 `ReasoningParser` 按 token id 找 `</think>`，把之前的放进 `reasoning`；之后的文本交给 `ToolParser`，如 `hermes` 从 `<tool_call>` 里抠出函数名和参数，其余作为 `content`。流式下每个 delta 调一次 `parse_delta()`，函数名整块发、参数按文本差分发；非流式结束后调一次 `parse()`。详见[第三章](#三一个-delta-怎么流过解析器)、[第六章](#六实例流式输出一个工具调用)。
[^q1]: 约束在前、解析在后。`tool_choice` 为 `required`、点名函数，或 `auto` 下有工具标 `strict: true` 时，`Parser.adjust_request()` 在请求进引擎前把它写成 `structured_outputs`（`hermes` 等解析器用模型原生格式的 structural tag，其余用工具参数的 JSON schema），之后走结构化输出的 grammar 编译与 bitmask，付同样的 TTFT 和 CPU 成本；不加约束的 `auto` 全靠模型自觉，格式坏了解析器退回 `content`。推理模式下两边共用一个边界：同一个 `--reasoning-parser` 在 API Server 和 EngineCore 各有一个实例，`</think>` 之前既不加掩码也不解析工具。详见[第四章](#四reasoning-parser按-token-id-找结束标记)、[第七章](#七和结构化输出的关系约束在前解析在后)。
