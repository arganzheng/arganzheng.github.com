---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（04）：从 messages 到 token：chat template 与请求渲染
date: 2026-06-28
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
---

> **更新 @2026-12-25**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准。token 数用 Qwen2.5-7B-Instruct 的 tokenizer 算出。

引擎只认 token：调度器、KV Cache、GPU 看到的都是一串 token id。客户端发来的却是对话消息、工具定义和图片。中间这一步翻译在 API Server 进程里完成，只用 CPU。

翻译不能随便拼。模型训练时见过的对话有固定格式：每一轮用什么标记开头、用什么标记结束，工具定义写在哪里。拼出来的格式和训练时不一样，模型的表现就会变差，而请求多半照样返回 HTTP 200。「工具从来不被调用」「模型停不下来」常常就出在这里。

> **一个 `/v1/chat/completions` 请求带着对话、工具定义和图片进来，它是怎么变成引擎看到的那串 token id 的？[^q0] 多轮对话里，怎样拼才能接着用上一轮的 KV？[^q1] 模板和模型不配时会出什么问题，怎么查？[^q2]**

反方向的翻译，也就是输出的 token 怎样变回 `content` 和 `tool_calls`，在[《从 token 到响应》](/tokens-to-response-output-parsing.html)里讲。

## 一、总览：从一个 HTTP 请求到一串 token id

### 1. 本篇的主线：先看拼出来是什么，再看怎样拼、拼错会怎样

全篇跟着同一个请求走：Qwen2.5-7B-Instruct 带一个查天气的工具 `get_weather`，用户先问深圳的气温，再问「那广州呢？」。先看它最后变成什么，再看中间的步骤和选择，最后看结果对不对会影响什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：拼出来是什么 → 怎样拼 → 拼得对不对有什么影响
flowchart TB
    subgraph HOW["怎样拼（第二到五章）"]
        direction TB
        C2["<b>对话被拼成什么样（第二章）</b><br/>• 5 条消息加 1 个工具<br/>• 7 段文本，232 个 token"]
        C3["<b>从请求到 token 的几步（第三章）</b><br/>• 校验、解析消息、套模板、分词<br/>• 展开图片、写约束、组装<br/>• 跟着一次工具调用，看每一步手里的数据"]
        C4["<b>用哪一份模板（第四章）</b><br/>• 按顺序找，找到就用<br/>• 带了工具，为什么跳过 processor 模板"]
        C5["<b>图片怎样进 prompt（第五章）</b><br/>• 先写 1 个占位，再换成 1369 个<br/>• 占位写在哪，由 content format 决定<br/>• CPU 上变成像素，GPU 上变成向量"]
        C2 -- "这个结果是怎样得到的" --> C3
        C3 -- "放大第 ③ 步「套模板」" --> C4
        C4 -- "放大第 ⑤ 步「展开图片」" --> C5
    end
    subgraph EFFECT["拼得对不对有什么影响（第六、七章）"]
        direction TB
        C6["<b>能不能命中 prefix cache（第六章）</b><br/>• 三次请求：166、211、232 个 token<br/>• 第三次只需要算 40 个"]
        C7["<b>模板和模型不配（第七章）</b><br/>• 现象、原因、检查办法"]
        C6 -- "格式错了还会答错" --> C7
    end
    C5 -- "下一轮会把历史重新拼一遍" --> C6
    classDef how fill:#eff9f4,stroke:#4b9477
    classDef eff fill:#eef5ff,stroke:#5880b4
    class C2,C3,C4,C5 how
    class C6,C7 eff
```

**说明**：

- [第二章](#二对话被拼成什么样)把请求和拼出来的 232 个 token 逐段对上；
- [第三章](#三从请求到-token-要走几步)走一遍中间的步骤，每一步改了什么；
- [第四章](#四用哪一份模板)放大「套模板」这一步：一个模型可能带着好几份模板，用的是哪一份；
- [第五章](#五图片怎样进-prompt)放大「展开图片」这一步：图片怎样在文本里占位，图片本身又在哪里处理；
- [第六章](#六拼出来的-token-能不能复用-kv)看多轮对话怎样接着用上一轮的 KV；
- [第七章](#七模板和模型不配时会怎样)列出常见故障和检查办法。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 对话被拼成什么样 | 请求、文本、token 三者的对应<br/>特殊 token 与 chat template |
| 三 | 从请求到 token 要走几步 | 渲染流水线的七步，每一步手里的数据<br/>工具调用参数的变化<br/>请求里哪些字段会影响结果 |
| 四 | 用哪一份模板 | 找模板的顺序<br/>带了工具为什么跳过 processor 模板 |
| 五 | 图片怎样进 prompt | 两种 content format 与图片占位<br/>一个占位换成多少个<br/>其他内容怎样传，图片的内容走哪条路 |
| 六 | 拼出来的 token 能不能复用 KV | prefix cache：三次请求各命中多少<br/>工具换顺序、去掉思考内容的影响 |
| 七 | 模板和模型不配时会怎样 | 故障对照表<br/>用 `/tokenize` 检查 |
| 八 | 本文小结 |  |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、对话被拼成什么样

### 1. 请求

这段对话已经走过一轮完整的工具调用，现在是第二个问题：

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

### 2. 拼出来的文本和 token

![请求里的内容、拼出的文本与 token 数的对应](/img/in-post/messages-to-tokens-chat-template-segments.svg)

**说明**：

- **紫色：工具段排在最前面。** 请求里没有 system 消息，模板补了一句默认的。后面接工具定义，再写一段说明，告诉模型用 `<tool_call>` 包一个 JSON 来调用工具；
- **橙色：历史工具调用被写回文本。** 格式就是紫色段里教的那一种；
- **绿色：工具结果放进一个 user 轮**，用 `<tool_response>` 包起来。Qwen2.5 的格式里没有单独的工具角色；
- **黄色：请求里没有，是模板补的。** `<|im_start|>assistant` 告诉模型「现在轮到你说」，模型从这里往后写。

工具很占地方：同一段对话不带 `tools`，拼出来只有 100 个 token，这一个工具就占了 132 个。

完整的文本如下：

```text title="Qwen2.5-7B-Instruct 的模板拼出的 prompt"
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

### 3. 特殊 token 和 chat template

`<|im_start|>` 和 `<|im_end|>` 看上去是一串字符，在 Qwen2.5 的词表里却各是**一个** token，id 是 151644 和 151645。这种专门用来标记结构、不表示普通文字的 token 叫**特殊 token**。模型靠它们分清每一轮从哪里开始、到哪里结束。

`<|im_end|>` 还有第二个用处：模型写完自己这一轮，也会输出它，引擎看到就停止生成。

这套格式每个模型都不一样，写在模型作者随权重发布的一段 Jinja 模板里，这就是 **chat template**。它通常在 `tokenizer_config.json` 的 `chat_template` 字段，或者单独的 `chat_template.jinja` 文件里。vLLM 不理解这个格式，只负责找到模板、把消息和工具填进去、拿回文本。

> [!NOTE] 工具调用的标记是一个 token，但不是特殊 token
>
> `<tool_call>`（151657）和 `</tool_call>`（151658）在 Qwen2.5 的词表里也各是一个 token，但没有标成特殊 token。区别在输出侧：把 token 还原成文本时，默认会删掉特殊 token；这两个标记不会被删，所以 tool parser 能在文本里找到它们。

> [!NOTE] 为什么格式不一样，模型就容易出错
>
> - **模型只会接着往下写**。它按训练时见过的样子，预测下一个 token。对话训练用的都是同一种格式，「看到 `<|im_start|>assistant` 就开始回答」「写完输出 `<|im_end|>`」都是在这种格式下学会的。
> - **标记错了，边界就没了**。`<|im_end|>` 表示一轮结束，在 Qwen2.5 的词表里是一个 token；换成 Llama 3 的 `<|eot_id|>`，会被切成 7 个普通 token，模型认不出这是一轮的结尾，例子见[第七章第 2 节](#2-例子把-llama-3-的模板用在-qwen25-上)。
> - **训练和推理要用同一份模板**。做过广告、推荐的人会很熟悉：离线用 Java、线上用 C++ 各写一遍特征处理，写得不一致，模型就会出错，所以两边要用同一份代码。chat template 也是这样，它跟着模型一起发布，推理时直接用这一份，不要自己再拼一遍。
> - **格式偏了，不一定完全失效**。文字内容多半还看得懂，但会不会调工具、会不会停下来就不可靠了。历史里的工具调用也一样，要按训练时的格式写回去，见[第三章第 2 节](#2-工具调用的参数字符串--对象--文本)。

## 三、从请求到 token 要走几步

### 1. 渲染流水线

#### 1.1 七步各做什么

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一个 chat 请求在 API Server 进程里从 JSON 变成 EngineCoreRequest
flowchart TB
  subgraph api["API Server 进程"]
    direction TB
    req["<b>ChatCompletionRequest</b><br/>• messages、tools、tool_choice<br/>• chat_template_kwargs、图片 URL"]
    chk["<b>① 校验：OnlineRenderer.render_chat()</b><br/>• 校验 tool_choice 与启动参数<br/>• tools → tool_dicts<br/>• 拒绝未受信任的请求级模板"]
    parse["<b>② 解析消息：parse_chat_messages()</b><br/>• messages → ConversationMessage<br/>• 图片收进 mm_data，留下占位标记<br/>• 历史 tool_calls 的 arguments：字符串 → dict"]
    tmpl["<b>③ 套模板：safe_apply_chat_template()</b><br/>• resolve_chat_template() 选模板<br/>• Jinja 渲染出 prompt 文本<br/>• add_generation_prompt 补上助手轮开头"]
    tok["<b>④ 分词：tokenize_prompts_async()</b><br/>• 文本 → token id<br/>• add_special_tokens=False"]
    mm["<b>⑤ 展开图片：_process_multimodal()</b><br/>• HF processor：图片 → 像素张量<br/>• 一个占位 → N 个，产出 PlaceholderRange"]
    adj["<b>⑥ 写约束：Parser.adjust_request()</b><br/>按 tool_choice 写入结构化输出约束"]
    ip["<b>⑦ 组装：InputProcessor.process_inputs()</b><br/>• 合并 generation_config 的停止 token<br/>• 组装 mm_features"]
    req -- "5 条消息，1 个工具" --> chk --> parse -- "arguments 已是 dict" --> tmpl -- "一段文本" --> tok
    tok -- "232 个 token id" --> mm -- "没有图片，原样通过" --> adj -- "auto，没有标 strict：不加约束" --> ip
  end
  ip -- "EngineCoreRequest（ZMQ）" --> core["<b>EngineCore 进程</b><br/>Scheduler 只看到 prompt_token_ids"]
```

方框里是每一步做什么，箭头上是例子里的请求走到这里变成了什么。只看第 2 条消息，也就是那次历史工具调用，它的内容这样变：

![一条历史工具调用从 JSON 字符串、dict、文本、24 个 token id 到 EngineCoreRequest，每一步手里的数据](/img/in-post/messages-to-tokens-chat-template-step-data.svg)

**说明**：

- **橙色是同一个参数**。它在请求里是字符串，解析后是 dict，套模板后是一段文本，分词后「深圳」只是一个 id：101119。
- **停止 token 在 ⑦ 里合并**。来源有两个：tokenizer 的 `eos_token` 是 151645（`<|im_end|>`），模型的 `generation_config.json` 里写了 151645 和 151643。
- **有图片时**，⑤ 把每段占位的起点和长度记在 `PlaceholderRange` 里，和像素一起放进 `mm_features`。
- **`required` 或点名函数时**，⑥ 把它变成一条结构化输出约束，放进 `sampling_params`。它影响的是输出，见[《从 token 到响应》第六章](/tokens-to-response-output-parsing.html#2-在采样时加约束)。

#### 1.2 每一步容易出错的地方

| 步骤 | 会出什么错 | 看到什么现象 |
|---|---|---|
| ① 校验 | 带了工具，服务端没有开工具解析。`auto` 需要 `--enable-auto-tool-choice` 加 `--tool-call-parser`，`required` 和点名函数需要 `--tool-call-parser` | 返回 400 |
| ① 校验 | 请求自带 `chat_template`，服务端没有开 `--trust-request-chat-template` | 返回 400 |
| ② 解析消息 | 自己拼 prompt、走 `/v1/completions` 时，忘了把 `arguments` 从字符串解析成对象 | 返回 200，历史调用的格式和训练时不同，例子见下一节 |
| ③ 套模板 | `chat_template_kwargs` 里写了模板不认识的变量 | 变量被过滤掉，不报错，也不生效 |
| ④ 分词 | 把 `add_special_tokens` 设成 `true`（默认 `false`），而模板已经写好了 BOS | 返回 200，开头有两个 BOS |

Table: 渲染流水线里容易出错的步骤

> [!NOTE] 七步跑在哪里，忙不过来怎么办
>
> ①到⑥由 `vllm/renderers/` 完成。套模板和分词放在线程池里跑，不会挡住别的请求收发，`--renderer-num-workers` 决定线程数。一个 API Server 进程忙不过来时，用 `--api-server-count` 多开几个。

### 2. 工具调用的参数：字符串 → 对象 → 文本

上一节的图里，第 ② 步最容易忽略：历史工具调用的参数要变一次类型。OpenAI 协议规定 `arguments` 是一个**字符串**，里面装着 JSON；而模板期待的是**对象**，它自己会转成文本：

![历史工具调用的参数怎样从字符串变成对象再变回文本](/img/in-post/messages-to-tokens-chat-template-arguments.svg)

vLLM 会自动做这次解析。如果你自己拼 prompt、直接调 `/v1/completions`，就要记得做，否则会得到图中红色的那一行。

### 3. 请求里哪些字段会影响结果

| 请求字段 | 影响什么 | 默认值 |
|---|---|---|
| `messages` | 对话内容 | 必填 |
| `tools` | 工具定义，写进 prompt 最前面 | 无 |
| `tool_choice` | `none`、`auto`、`required` 或点名一个函数，主要影响输出侧怎样解析和约束。<br/>`none` 时工具定义仍然写进 prompt；服务端开了 `--exclude-tools-when-tool-choice-none` 才去掉 | 有工具时 `auto`，没有时 `none` |
| `add_generation_prompt` | 末尾要不要补上「轮到助手说」的标记 | `true` |
| `continue_final_message` | 最后一条助手消息不结束，让模型接着写。用来给回答预填开头 | `false` |
| `chat_template_kwargs` | 传给模板的变量，例如 Qwen3 的 `enable_thinking` | 服务端 `--default-chat-template-kwargs` 的值；两边都设时以请求为准 |
| `reasoning_effort` | 设了它而没设 `enable_thinking` 时，`none` 换算成关闭思考，其他值换算成打开 | 无 |
| `chat_template` | 请求自带模板。服务端开了 `--trust-request-chat-template` 才接受 | 无 |
| `add_special_tokens` | 模板之外，要不要再加 BOS 等特殊 token | `false` |

Table: chat 请求里影响 prompt 的字段

`add_generation_prompt` 和 `continue_final_message` 不能同时为真：一个是新开一轮，一个是接着上一轮写。

## 四、用哪一份模板

### 1. 找模板的顺序

「套模板」之前要先选定模板。一个模型可能带着不止一份模板，vLLM 按顺序找，找到就用：

| 顺序 | 来源 | 什么时候用 |
|---:|---|---|
| 1 | 启动参数 `--chat-template` | 你自己指定了文件或模板文本 |
| 2 | vLLM 自带、强制替换的模板 | 只有 SigLIP、ShieldGemma 2 等少数模型 |
| 3 | 模型的 processor 模板 | 多模态模型，而且请求**没有带** `tools` |
| 4 | tokenizer 的模板 | 多数文本模型走到这里，例子里的 Qwen2.5 就是 |
| 5 | vLLM 自带的兜底模板 | 模型没有发布模板，而 vLLM 恰好备了一份 |

Table: vLLM 找 chat template 的顺序

五处都没有，请求就报错。

### 2. 带了工具，为什么跳过 processor 模板

表里第 3 行有个条件：请求没有带 `tools`。processor 模板往往只管图片、不支持工具，所以带工具的请求跳过它，去用 tokenizer 的模板。

但这不保证工具一定能写进去。Qwen2.5-VL-7B-Instruct 的两份模板都没有处理工具的部分，这时要用 `--chat-template` 换一份支持工具的。

## 五、图片怎样进 prompt

### 1. 占位写在哪：两种 content format

模板处理的是文本，图片放不进去，只能先写一个占位标记。占位由谁写，取决于模板怎样读取消息的 `content`。vLLM 把模板分成两种 **content format**：

| content format | 模板拿到的 `content` | 图片占位由谁写 | 占位的位置 |
|---|---|---|---|
| `openai` | 内容块列表，图片是其中一块 `{"type": "image"}` | 模板：遍历到图片块时写下 | 和内容块的顺序一致 |
| `string` | 一整段字符串 | vLLM：先写进字符串，再交给模板 | 默认都放到文字前面；开了 `--interleave-mm-strings` 才按原来的顺序交错 |

Table: 两种 content format 下图片占位的写入方式

vLLM 默认分析模板的 Jinja 语法来判断：有遍历 `message['content']` 的循环就是 `openai`，没有就是 `string`。也可以用 `--chat-template-content-format` 指定。Qwen2.5-VL 自带的模板是 `openai`。下面假设给它换一份 `string` 的模板，对比同一条消息，占位写在哪里、又怎样从 1 个变成 1369 个：

![两种 content format 下图片占位的位置，以及占位怎样展开](/img/in-post/messages-to-tokens-chat-template-image-placeholder.svg)

**说明**：

- **占位标记相同，区别只在位置**：两种 content format 写下的都是 `<|vision_start|><|image_pad|><|vision_end|>`；
- **数量由分辨率决定**：1024×1024 的图在 Qwen2.5-VL 里切成 37×37 个格子，所以是 1369 个 token。

### 2. 其他类型的内容怎样传

除了图片，其他类型的内容分两种情况，看 vLLM 的聊天接口有没有对应的内容块：

| 内容 | 内容块的 `type` | 怎样进模型 |
|---|---|---|
| 图片 | `image_url` | 先写占位，再换成图片的向量 |
| 视频 | `video_url` | 同上：抽出若干帧，占位换成这些帧的向量 |
| 音频 | `input_audio`、`audio_url` | 同上：占位最后换成音频编码器输出的向量 |
| Markdown、代码、纯文本 | `text` | 本来就是文字，直接写进 `content` |
| Word、PDF、PPT | 没有 | 应用先处理：抽出文字，用 `text` 传；或把每页转成图片，用 `image_url` 传 |

Table: 各类内容怎样传给 vLLM v0.35.0 的聊天接口

图片、视频、音频还要**模型本身支持**。例如 Qwen2.5-VL 能看图片和视频，不能听音频。文档里排版、图表重要时，转成图片保留得更全，但占的 token 也更多。

### 3. 图片的内容走另一条路

占位只说明「这里有一张图」，1369 个 token id 全都一样，没有图片的内容。内容这样进模型：

1. **API Server 在 CPU 上**把图片变成像素张量，同时按尺寸算出占位的个数。这一步不跑神经网络；
2. **Worker 在 GPU 上**用 ViT（多模态模型里专门看图的那部分网络）看图，算出 1369 个向量，填进占位的位置，再交给语言模型；
3. **所以有图片的请求，发给引擎的不只是 token id**，还有像素张量。Scheduler 不看像素，只看图片占哪几个位置。

每一步的尺寸怎样变、ViT 的输出怎样缓存、一步最多编码几张图，见[《multi-LoRA 与多模态》第三章](/request-shapes-multi-lora-and-multimodal.html#三多模态图片位置的-embedding-来自-encoder)。

## 六、拼出来的 token 能不能复用 KV

模型读过的每个 token 都会在显存里留下一份 KV。下一个请求的开头如果和它逐个 token 相同，就不用重算，这就是 **prefix cache**。KV 按固定大小的 block 存放，v0.35.0 默认每个 block 64 个 token，只有写满的 block 才能复用。怎样存、怎样查找在[《KV Cache》](/kv-cache-memory-core.html#四prefix-cache命中怎么找谁先被驱逐)里讲，这里只看一件事：模板拼出来的 token 前面有多长是一样的。

### 1. 一段对话，三次请求

例子里的对话其实发了三次请求。第一次问深圳，模型要求调用工具；第二次带上工具结果，模型给出气温；第三次才问广州。每一次都把前面的对话重新拼一遍：

![同一段对话的三次请求各能复用多少 KV](/img/in-post/messages-to-tokens-chat-template-kv-reuse.svg)

**说明**：

- **第一次**：prompt 166 个 token，全部要算。模型接着生成 20 个，总共 186 个，186 ÷ 64 = 2 余 58，写满 2 个 block；
- **第二次**：前 186 个 token 和上次完全相同，但只有 2 个写满的 block 能用，所以复用 2 × 64 = 128 个，再算 211 − 128 = 83 个；
- **第三次**：上一次又生成了 8 个，结束时一共 219 个，219 ÷ 64 = 3 余 27，写满 3 个 block。所以复用 3 × 64 = 192 个，再算 232 − 192 = 40 个。

模型上一轮**生成**的 token 也能复用。前提是模板把它重新拼出来时一个 token 都不差，这也是[第三章](#2-工具调用的参数字符串--对象--文本)的参数要先解析成对象的原因之一。

### 2. 哪些改动会让复用失效

从第一个不同的 token 开始，它所在的 block 和后面所有的 block 都要重算。所以越靠前的内容，改动的代价越大：

| 改动 | 从哪里开始不同 | 结果 |
|---|---|---|
| 两个工具换了顺序 | 287 个 token 里的第 69 个 | 只有第 1 个 block 能用，其余 223 个重算 |
| 有的请求带工具，有的不带 | 第 19 个 | 一个 block 都不能用 |
| Qwen3 的历史思考内容 | 第一处被去掉的思考内容 | 用户问了新问题，模板就去掉之前各轮 `<think>` 里的内容，那里往后都不能用 |

Table: 几种改动对 prefix cache 命中的影响

第一行画出来是这样。两个工具 `get_weather` 和 `get_time`，只是换了先后：

![两个工具换了顺序，第 69 个 token 开始不同，只有第 1 个 block 的 64 个能复用](/img/in-post/messages-to-tokens-chat-template-tool-order.svg)

第三行要看清范围。Qwen3 的模板只去掉**最后一个用户问题之前**的思考内容。Agent 连续调用工具时，中间没有新的用户问题，这几步的思考都留着，KV 一直能接着用，前提是客户端把思考内容也传回来；用户再问下一句，前面的思考才一起去掉。

因此同一个应用的请求，工具列表要保持**相同的内容和相同的顺序**；会变的东西，例如当前时间，尽量放到对话后面。

## 七、模板和模型不配时会怎样

### 1. 故障对照表

| 现象 | 原因 | 怎么处理 |
|---|---|---|
| 带工具的请求返回 400 | 服务端没有开工具解析 | 加 `--enable-auto-tool-choice` 和 `--tool-call-parser` |
| 返回 200，工具从来不被调用 | 模板里没有写入工具的部分，模型不知道有工具 | 换一份支持工具的模板。vLLM 在 `examples/` 里备了一批，文件名以 `tool_chat_template_` 开头 |
| 模型调用了工具，`tool_calls` 却是空的，调用文本出现在 `content` 里 | 模板教的格式和 `--tool-call-parser` 认的格式不同 | 两者配成一对，见[《从 token 到响应》第五章](/tokens-to-response-output-parsing.html#五抠出工具调用) |
| `tool_calls` 是空的，`content` 里是一段没有 `<tool_call>` 的 JSON | 格式配对了，但模型这一次漏写了标记。`auto` 不约束格式，偶尔会这样 | 给工具标 `strict: true` 不够，它只在 `<tool_call>` 出现之后才约束；一定要调用时用 `required` |
| 答非所问，或者一直写到 `max_tokens` | 用了别的模型的模板 | 换回模型自己的模板 |
| 回答正常，但写完一轮不停，接着往下编 | 模板用来结束一轮的 token 不在停止集合里：既不是 tokenizer 的 `eos_token`，也不在 `generation_config.json` 的 `eos_token_id` 里 | 补上 `eos_token_id`，或者在请求里加 `stop_token_ids` |
| 模型替用户接着说话 | 末尾缺少「轮到助手说」的标记，多见于自己拼 prompt 的客户端 | 保持 `add_generation_prompt` 为 `true` |
| 关了思考，模型照样思考 | 模板里没有这个变量，传进去的 `chat_template_kwargs` 被过滤掉 | 查模板支持哪些变量 |

Table: 模板相关的常见故障

除了第一行，其余都返回 200，所以从状态码看不出问题。

启动时能查出来的只有一部分：例如给 Qwen2.5 配 `--reasoning-parser deepseek_r1`，它的词表里没有 `<think>` 这个 token，服务会直接启动失败。

> [!NOTE] 换了 generation config，停止 token 从哪里读
>
> - `--generation-config vllm`：只是不用模型自带的采样默认值，`eos_token_id` 照样会读，不会造成表里的「不停」。
> - `--generation-config <路径>`：停止 token 改从这个目录里读，漏写 `eos_token_id` 就会少掉一部分。

### 2. 例子：把 Llama 3 的模板用在 Qwen2.5 上

「用了别的模型的模板」为什么会停不下来，看两种结束标记怎样分词就清楚了：

![Qwen2.5 与 Llama 3 的结束标记在 Qwen2.5 词表里的切分](/img/in-post/messages-to-tokens-chat-template-end-marker.svg)

`<|eot_id|>` 在 Llama 3 里是一个特殊 token，到了 Qwen2.5 的词表里只是 7 个普通 token。模型看到的是一段没见过的文字，分不清每一轮的边界。它自己用来结束的 `<|im_end|>` 在整段 prompt 里一次也没出现过，所以它不一定会输出这个 token；不输出，就只能写到 `max_tokens`。

### 3. 怎么检查

vLLM 提供 `POST /tokenize`，它走的是和真实请求相同的渲染代码，返回的就是引擎会看到的 token：

```bash
curl http://localhost:8000/tokenize -H 'Content-Type: application/json' -d '{
  "model": "Qwen/Qwen2.5-7B-Instruct",
  "messages": [{"role": "user", "content": "那广州呢？"}],
  "tools": [{"type": "function", "function": {"name": "get_weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
  "return_token_strs": true
}'
```

拿到结果后依次看：

1. 工具名在不在里面；
2. 轮次标记是不是单个 token，有没有被切碎；
3. 最后几个 token 是不是「轮到助手说」的标记。

> [!NOTE] Java 经验参照：格式约定有一端在权重里
>
> 序列化的双方平时共用一份 schema，写错了编译期或测试里就能发现。这里有三方：模板教的格式、模型训练时学到的格式、输出解析器认的格式。中间那一方写在权重里，没有代码可以检查，配错了也不抛异常。所以上线前要用一个真实请求，把拼出来的 prompt 和解析后的响应都打印出来看一遍。

## 八、本文小结

- **拼什么**：chat template 把消息和工具拼成模型训练时的格式。例子里 5 条消息加 1 个工具是 232 个 token，其中工具占 132 个，排在最前面。
- **怎样拼**：校验、解析消息、套模板、分词、展开图片、写约束、组装，都在 API Server 进程里。引擎收到的是 token id；有图片时，再加上像素张量，由 Worker 上的 ViT 变成向量。
- **为什么要拼得一致**：历史对话每一轮都会重新拼，和上次逐个 token 相同才能命中 prefix cache。工具列表的内容和顺序要固定。
- **配错了怎么查**：多数故障返回 200。用 `/tokenize` 看工具在不在、标记有没有被切碎、末尾对不对。

## 九、自测

1. 例子里的请求去掉 `tools`，prompt 从 232 个 token 变成多少？这个数字说明工具放在 prompt 里有什么代价？

   <details markdown="1"><summary>答案</summary>

   变成 100 个。一个很简单的工具就占了 132 个 token，每个带工具的请求都要付这份开销；好在它排在最前面，工具列表相同的请求可以复用这部分 KV。

   </details>

2. 第三次请求的 prompt 是 232 个 token，前 219 个都和上一次相同，为什么只能复用 192 个？

   <details markdown="1"><summary>答案</summary>

   KV 按 block 复用，每个 block 64 个 token，只有写满的 block 才算。219 个 token 写满 3 个 block，也就是 192 个，剩下的 27 个在没写满的第 4 个 block 里。

   </details>

3. 两批请求发给同一个服务，工具都一样，但第二批每次把工具顺序随机打乱。两批的 KV 复用有什么区别？

   <details markdown="1"><summary>答案</summary>

   第一批共享整个工具段。第二批从第一个工具名开始就可能不同，例子里两个工具换顺序后，287 个 token 只剩第 1 个 block 的 64 个能用，后面的对话全部要重算。

   </details>

4. 给 Qwen2.5-7B-Instruct 的请求带上 `chat_template_kwargs={"enable_thinking": false}`，会报错吗？拼出来的 prompt 有变化吗？

   <details markdown="1"><summary>答案</summary>

   不报错，也没有变化。Qwen2.5 的模板里没有这个变量，vLLM 直接忽略它。换成 Qwen3 就有区别：它的模板会在末尾多写一段空的 `<think></think>`，模型看到思考已经结束，就直接回答。

   </details>

5. 一个 Qwen2.5-7B-Instruct 服务换上了 Llama 3 的模板。请求都返回 200，但很多回答一直写到 `max_tokens`。为什么？用什么办法确认？

   <details markdown="1"><summary>答案</summary>

   Llama 3 的 `<|eot_id|>` 在 Qwen2.5 的词表里是 7 个普通 token，模型认不出轮次边界；它自己的结束标记 `<|im_end|>` 没有在 prompt 里出现过，不一定会输出。用 `POST /tokenize` 加 `return_token_strs`，可以看到标记被切成了 `<`、`|`、`e`、`ot`、`_id`、`|`、`>`。

   </details>

[^q0]: 在 API Server 进程里走七步：校验请求；把消息解析成模板认识的样子，图片单独收起来；用 chat template 渲染成模型训练时的格式；分词；把图片占位换成实际数量；按 `tool_choice` 写输出约束；加上停止 token，组装成 `EngineCoreRequest`。例子里 5 条消息加 1 个工具得到 232 个 token。模板依次从启动参数、vLLM 的强制替换、processor（不带工具时）、tokenizer、vLLM 的兜底文件里找。详见[第二章](#二对话被拼成什么样)、[第三章](#三从请求到-token-要走几步)、[第四章](#四用哪一份模板)、[第五章](#五图片怎样进-prompt)。
[^q1]: 重新拼出来的历史必须和上次逐个 token 相同，并且以写满的 block 为单位复用。例子里第二次请求 211 个 token 复用 128 个，第三次 232 个复用 192 个，只算 40 个。工具列表排在最前面，内容或顺序一变，后面几乎都要重算；Qwen3 的模板会去掉最后一个用户问题之前的思考内容，那里往后都不能复用。详见[第六章](#六拼出来的-token-能不能复用-kv)。
[^q2]: 多数返回 HTTP 200，只是结果不对：模板没写入工具，工具从不被调用；调用格式和解析器不配，调用文本留在 `content` 里；用了别的模型的标记，答非所问或停不下来；末尾缺少助手标记，模型替用户说话；模板不认识的开关被忽略。用 `POST /tokenize` 看拼出来的 token：工具在不在、标记有没有被切碎、末尾对不对。详见[第七章](#七模板和模型不配时会怎样)。
