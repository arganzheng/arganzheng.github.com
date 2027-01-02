---
layout: post
series: deep-dive-into-vllm
title: 大模型推理系统揭秘（08）：从 token 到响应：流式还原与工具调用解析
date: 2026-07-02
tags: [AI, AI-Infra, Inference]
catalog: true
updated: 2027-01-02
---

> **更新 @2026-12-25**：本文引用的是 vLLM v0.35.0（2026-12-08 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

> **版本说明**：实现以 vLLM v0.35.0（tag `4cc0dd4`）为准。文中的 token id 用 Qwen2.5-7B-Instruct 等模型的 tokenizer 算出；逐步的解析结果由 v0.35.0 的解析代码跑出，模型的输出文本是假设的。

引擎每走一步，给每个请求吐出一个新 token（开了投机解码时可能是几个）。客户端要的却是一条有结构的消息：正文放在 `content`，工具调用放在 `tool_calls`，推理模型的思考过程放在 `reasoning`。流式输出时，这些还要边生成边分好。

这一步在 API Server 进程里完成，是[《从 messages 到 token》](/messages-to-tokens-chat-template.html)的反方向：那一篇的模板教模型用什么格式调用工具，这一篇的 tool parser 就要认什么格式。线上常见的「`tool_calls` 是空的」「客户端收到半截 JSON」都出在这里。

> **一个 token 从引擎出来，经过谁的手才到客户端？[^q0] token 怎样还原成文本，为什么有的 token 到了却什么都不发？[^q1] 文本怎样分成 `reasoning`、`tool_calls` 和 `content`？[^q2] 模型把工具调用的格式写坏了会怎样，怎样保证不写坏？[^q3]**

## 一、总览：从一个新 token 到一段响应

### 1. 本篇的主线：先还原文本，再切成字段，最后保证格式

全篇接着上一篇的请求走：Qwen2.5-7B-Instruct 带一个 `get_weather` 工具，232 个 token 的 prompt，最后一句是「那广州呢？」。假设模型回了 20 个 token，内容是一次工具调用。内容按一个 token 经过的顺序安排：先看谁来处理，再看三道加工，最后看加工不了的坏格式怎么办。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：谁来处理 → 还原文本 → 切出思考 → 抠出工具调用 → 保证格式
flowchart TB
    C2["<b>一个 token 怎样回到客户端（第二章）</b><br/>• output_handler() 还原文本<br/>• 每个请求一个 generate() 解析并发送"]
    subgraph WORK["三道加工（第三到五章）"]
        direction TB
        C3["<b>从 token 到文本（第三章）</b><br/>• 半个字先不发<br/>• 可能是 stop 字符串的先扣住"]
        C4["<b>reasoning parser 切出思考过程（第四章）</b><br/>• 找到思考结束的标记<br/>• 之前进 reasoning，之后进 content"]
        C5["<b>tool parser 抠出工具调用（第五章）</b><br/>• 函数名完整了才发<br/>• 参数来多少发多少"]
        C3 -- "文本" --> C4
        C4 -- "思考结束之后的文本" --> C5
    end
    C6["<b>格式写坏了怎么办（第六章）</b><br/>• 流式和非流式结果不同<br/>• 在采样时加约束：structural tag 或 JSON schema"]
    C2 -- "放大「还原」和「解析」" --> C3
    C5 -- "tool parser 只能认，不能改" --> C6
    classDef who fill:#f5f5f5,stroke:#616161
    classDef work fill:#eff9f4,stroke:#4b9477
    classDef guard fill:#eef5ff,stroke:#5880b4
    class C2 who
    class C3,C4,C5 work
    class C6 guard
```

**说明**：

- [第二章](#二一个-token-怎样回到客户端)看两个进程和两类协程的分工；
- [第三章](#三从-token-到文本)讲哪些 token 到了不能马上发；
- [第四章](#四切出思考过程)先看三道加工怎样接起来，再讲怎样判断思考在哪里结束；
- [第五章](#五抠出工具调用)跟着 20 个 token 走一遍；
- [第六章](#六格式写坏了怎么办)比较几种 `tool_choice` 各能保证什么。

### 2. 本文的章节安排

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 一个 token 怎样回到客户端 | 两类协程的分工<br/>一个 chunk 不一定是一个 token |
| 三 | 从 token 到文本 | 一个字跨两个 token<br/>stop 字符串的扣留<br/>停止 token |
| 四 | 切出思考过程 | 三道加工怎样接起来<br/>按 token id 找边界<br/>为什么还要看 prompt<br/>`deepseek_r1` 的流式切分 |
| 五 | 抠出工具调用 | 要打开的参数<br/>20 个 token 逐步看<br/>tool parser 和模板配对<br/>工具由谁执行<br/>流结束时和非流式请求 |
| 六 | 格式写坏了怎么办 | 流式和非流式的不同结果<br/>约束的两种写法：structural tag 与 JSON schema<br/>`tool_choice` 与约束、`finish_reason` 对照<br/>和 JSON 输出格式一起用 |
| 七 | 本文小结 |  |
| 八 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、一个 token 怎样回到客户端

### 1. 两类协程的分工

#### 1.1 从 GPU 到客户端经过哪几站

GPU 采样出一个 token 以后，一站一站回到客户端：

![一个 token 的回程：ModelRunner 采样后，EngineCore 主线程立刻回到 schedule()；序列化在输出线程，detokenize 与 stop 检查在 API Server 进程](/img/in-post/vllm-request-lifecycle-token-return.svg)

**说明**：

- **EngineCore 的主线程不等人**。它把 `EngineCoreOutputs` 放进 `output_queue`，立刻回去排下一步；序列化和发送由输出线程做。所以 detokenize 再慢，也拖不住 GPU。
- **代价是 stop 字符串晚一步才停**。它要在还原出的文本里找，EngineCore 看不到，见[第三章](#2-stop-字符串要提前扣住)。停止 token 不受影响，主线程在 `update_from_output()` 里就能判断。

#### 1.2 API Server 里的两类协程

图的右边两列在 API Server 进程里，是两类协程：`output_handler()` 全局只有一个，`AsyncLLM.generate()` 每个请求一个。把这一段放大，看一步里有好几个请求时它们怎样接力：

![一步的输出在 API Server 进程里怎样经过 output_handler() 和各请求的 generate()](/img/in-post/tokens-to-response-output-parsing-runtime.svg)

**说明**：

- **A 正在写工具调用**。它前面已经写出 `{"name": "get_weather`，这一步来的 token 是 `",`，也就是函数名后面的右引号和逗号。右引号一到，函数名才算完整，于是发出 `tool_calls`。只看 `",` 看不出是工具调用，要和累计的文本一起看，[第五章](#2-20-个-token-逐个看)逐个 token 走一遍；
- **B 在写普通回答**。「广州」前面没有 `<tool_call>`，直接作为 `content` 发出；
- **C 的客户端收得慢**。上一个 chunk 还没发完，C 的 `generate()` 停在 `yield`，没有来取。两步的文本就在 `RequestOutputCollector` 里拼在一起，下次一次取走。

#### 1.3 `output_handler()` 和 `generate()` 怎样交接

两类协程不直接调用对方，中间隔着 `RequestOutputCollector`：一边放，一边取。

```python title="两类协程的交接（节选自 vllm/v1/engine/async_llm.py 与 output_processor.py，有删减）"
# 每个请求一个：AsyncLLM.generate()
q = await self.add_request(request_id, prompt, sampling_params)  # ① 创建 collector 并注册，再把请求发给 EngineCore
finished = False
while not finished:
    out = q.get_nowait() or await q.get()                        # ④ 有就取走，没有就等
    finished = out.finished
    yield out                                                    # ⑤ 交给 OpenAIServingChat

# 全局一个：output_handler()
while True:
    outputs = await engine_core.get_output_async()               # ② 等 EngineCore 这一步的输出
    output_processor.process_outputs(outputs.outputs)            # ③ 逐个请求还原文本，放进它的 collector

# OutputProcessor.process_outputs() 里，对每个请求：
req_state = self.request_states.get(req_id)
req_state.queue.put(request_output)                              # queue 就是 ① 创建的 collector
```

请求 C 收得慢，它的 collector 在两步里这样变：

![请求 C 的 collector：先放进「广州」，没取走又来「现在」，拼成「广州现在」，一次取走后变空](/img/in-post/tokens-to-response-output-parsing-collector-states.svg)

按编号看：

1. **请求进来时建立联系**。`generate()` 新建一个 collector，注册到 `OutputProcessor` 里，两边从此拿着同一个。
2. **每一步等输出**。`output_handler()` 在第一个请求进来时启动，之后一直循环。
3. **放进去**。`process_outputs()` 还原文本，检查有没有命中 `stop` 字符串，再 `put()` 进 collector。
4. **取出来**。有就直接取走，省一次协程切换；没有就等 `put()` 唤醒。
5. **交给上一层**。`OpenAIServingChat` 用 `async for` 遍历 `generate()`，每拿到一份就解析，写成一个 chunk 发给客户端，发完才要下一份。流式响应用的是 SSE（Server-Sent Events，服务器持续推送的文本流），发一次叫一个 chunk。

> [!NOTE] 两个容易问到的细节
>
> - **`put()` 不等待**。collector 是空的就放下，并唤醒在等的协程；还有没取走的，就把新文本拼在后面。所以一个客户端收得再慢，也拖不住 `output_handler()`。
> - **客户端断开时**，`generate()` 被取消，并通知引擎停止生成。

> [!NOTE] 请求很多时，协程怎样不互相拖慢
>
> 两类协程都跑在同一个线程的事件循环里，轮流执行。一步里请求很多时，`output_handler()` 每处理 128 个请求就让一次，免得别的协程一直等。
>
> 还原和解析都是 CPU 上的工作，不占 GPU，也不占引擎的调度循环。忙不过来时，用 `--api-server-count` 多开几个 API Server 进程。

### 2. 一个 chunk 不一定是一个 token

chunk 和 token 的数量经常对不上：

- **多个 token 合成一个 chunk**：第 1 节的图里，C 的客户端收得慢，`RequestOutputCollector` 里的「广州」还没取走，「现在」又到了，两段就合并，下次一起发。投机解码一步接受几个 token 时，也是一个 chunk；
- **有的 token 不产生 chunk**：下面三章会看到很多这样的例子。

所以统计输出 token 数要看响应里的 `usage`，不能数 chunk。

## 三、从 token 到文本

还原文本叫 detokenize，难点在「流式」：一个 token 到了，它对应的文字不一定能马上发。有三种情况：

![一个字跨两个 token，以及 stop 字符串的扣留](/img/in-post/tokens-to-response-output-parsing-detokenize.svg)

### 1. 一个字跨两个 token

tokenizer 切的是字节，不是字。常用字一般有自己的 token，少见的字和表情会被切成几段。图中上半部分，红包表情 🧧 的 4 个字节分在两个 token 里：第一个只有前 3 个字节，还不是一个完整的字，这一步就什么都不发；第二个补上最后 1 个字节，才把 🧧 整个发出去。

如果客户端自己拿 token id 逐个解码，就会在这里看到乱码「�」。要连着前面的 token 一起解码才对，vLLM 的 `IncrementalDetokenizer` 做的就是这件事，它为每个请求记住还没凑齐的字节。

### 2. `stop` 字符串要提前扣住

#### 2.1 什么时候要用它

请求可以用 `stop` 指定几个字符串，例如 `"stop": ["观察："]`，模型写到这里就停，这个字符串本身不返回。它用在模型不会自己停在想要的位置时：

| 场景 | 例子 | 不设会怎样 |
|---|---|---|
| 文本格式的 Agent（ReAct） | `["观察："]` | 模型自己把工具结果编出来 |
| base 模型做问答、few-shot | `["\n\n问："]` | 答完一题，接着自己出下一题 |
| 代码补全 | `["\ndef ", "\nclass "]` | 补完当前函数，继续写别的函数 |
| 只要一行或一段 | `["\n"]`、`["</answer>"]` | 后面带上多余的解释 |

Table: 什么时候会用 stop 字符串

对话模型说完会自己输出结束符，工具调用也有专门的格式，所以日常聊天基本不用设。

#### 2.2 和另外两种停止条件的区别

三种停止条件容易混在一起：

| 停止条件 | 谁定的 | 怎样判断 | 在哪判断 |
|---|---|---|---|
| 结束符（EOS token） | 模型自带，训练时学会说完就输出它 | 比较 token id | EngineCore |
| `stop_token_ids` | 用户在请求里指定 | 比较 token id | EngineCore |
| `stop` 字符串 | 用户在请求里指定 | 还原成文本再找 | API Server |

Table: 三种停止条件

`stop` 字符串不能也按 token id 比较，因为同一段文字可能有不同的切法，还可能和前后的字切在一起，没有固定的 token id。

#### 2.3 扣住多少字：最长的长度减 1

检查文本带来一个问题：「观察」两个字先到，这时还不知道后面是不是「：」。已经发出去的文字收不回来，所以只能先扣住。

扣多少字由最长的 `stop` 字符串决定：**长度减 1**。如果整个字符串都到齐了，马上就能判断命中；还没到齐时，末尾最多有「长度减 1」个字可能是它的开头。

「观察：」长 3 个字，末尾就始终扣住 2 个字。看图中下半部分的后四步：

1. 「广州」到，已还原「先查广州」，扣住末尾的「广州」，发出「先查」；
2. 「。」到，扣住「州。」，发出「广」；
3. 「观察」到，扣住「观察」，发出「州。」；
4. 「：」到，凑成「观察：」，命中，这 3 个字丢掉，不发。

`stop` 字符串设得很长，每个 chunk 里的文字就会晚到相应的长度；生成结束时扣住的文字会一起发出。

#### 2.4 命中之后，通知引擎停止

`stop` 字符串的检查在 API Server 里做，引擎不知道。命中之后，API Server 要反过来发 ABORT 通知引擎停止，不然引擎会一直算到结束符或 `max_tokens`。ABORT 到达之前，GPU 可能已经多算了一步，多出来的 token 会被丢掉。

### 3. 停止 token 不进文本

`<|im_end|>` 这样的停止 token 由引擎自己判断，不需要还原文本，所以没有上面的延迟。它会触发结束，但不会出现在 `content` 里。

其他特殊 token 默认也会从文本里删掉，由请求的 `skip_special_tokens` 控制。有的模型把工具调用的标记设成了特殊 token，删掉之后 tool parser 就找不到了。所以请求带工具时，`hermes` 等 tool parser 会自动把这个选项关掉。

## 四、切出思考过程

### 1. 三道加工怎样接起来

一步新增的文本和 token id 叫一个 **delta**。上一章把它还原成文本，接下来它要先后经过两个 parser，才能变成响应里的字段：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：一步采出的 token 在 API Server 进程里变成 OpenAI 响应字段
flowchart TB
  core["<b>EngineCore 进程</b><br/>EngineCoreOutputs：每个请求本步的新 token id"]
  subgraph api["API Server 进程"]
    direction TB
    det["<b>OutputProcessor + IncrementalDetokenizer</b><br/>（第三章）<br/>• 增量 detokenize 出 delta_text<br/>• 检查 stop 字符串，停止 token 不进文本<br/>• 按 skip_special_tokens 删特殊 token"]
    rp{"推理已结束？<br/>StreamState.reasoning_ended"}
    rs["<b>ReasoningParser</b><br/>（第四章）<br/>• extract_reasoning_streaming() 切出 reasoning<br/>• is_reasoning_end_streaming() 看到结束标记就切换阶段"]
    tp["<b>ToolParser</b><br/>（第五章）<br/>• auto：extract_tool_calls_streaming()<br/>• required / 点名函数：JSON 路径或同一个 parser"]
    dm["<b>DeltaMessage</b><br/>• reasoning<br/>• content<br/>• tool_calls"]
    sse["<b>SSE chunk</b><br/>choices#91;0#93;.delta，最后一个带 finish_reason"]
    det --> rp
    rp -- "否" --> rs
    rp -- "是" --> tp
    rs -- "结束标记之后的文本" --> tp
    rs --> dm
    tp --> dm --> sse
  end
  core -- "ZMQ" --> det
```

**说明**：

- **两个阶段由一个标志区分**。入口是 `Parser.parse_delta()`，它看 `reasoning_ended`。推理阶段（模型在写思考过程）里它是假，delta 交给 reasoning parser；结束标记一到就置真，从此都交给 tool parser。
- **没配的 parser 直接跳过**。没配 reasoning parser，从第一个 token 起就在工具阶段；两个都没配，delta 原样作为 `content`。
- **每个请求一份状态**。`StreamState` 跟着 parser 实例走，请求之间互不影响。

### 2. 找到思考结束的标记

推理模型先写一段思考，再写正式回答，中间用 `</think>` 之类的标记隔开。启动时用 `--reasoning-parser` 指定模型对应的 reasoning parser，vLLM 就会把标记之前的放进 `reasoning`，之后的放进 `content`，标记本身不发。

`</think>` 在这些模型的词表里是单个 token，所以判断边界时比较 token id 就够了，不需要在文本里搜索。

相关的参数和请求字段：

| 参数 | 作用 | 默认值 |
|---|---|---|
| `--reasoning-parser <名字>` | 选 reasoning parser | 空，不切分思考 |
| `--reasoning-parser-plugin` | 从一个 Python 文件注册自己写的 reasoning parser | 空 |
| 请求字段 `include_reasoning` | `false` 时不返回 `reasoning`。这时连 logprobs 和 token id 也不返回，防止从里面还原出思考内容 | `true` |

Table: 切分思考相关的启动参数和请求字段

> [!NOTE] 不返回思考，不等于不思考
>
> `include_reasoning: false` 只是不返回，模型照样会思考，token 照样要算。有一个例外：请求同时带了输出约束时，约束会从第一个 token 就开始生效，不再等思考结束，模型也就写不出正常的思考过程。不想让模型思考，要用[模板的开关](/messages-to-tokens-chat-template.html#3-请求里哪些字段会影响结果)。

### 3. 为什么还要看 prompt

#### 3.1 输出里都没有 `<think>`，结果却相反

只看输出不能确定开头那一段是不是思考。下面两个模型，输出里都没有 `<think>`，结果却相反：

![两个模型的 prompt 末尾与输出各进哪个字段](/img/in-post/tokens-to-response-output-parsing-reasoning-boundary.svg)

**说明**：

- **DeepSeek-R1-Distill**：模板已经在 prompt 末尾写了 `<think>`，模型接着写思考内容，输出里只会出现 `</think>`；
- **Qwen3 关闭思考**：模板在 prompt 末尾写了一对空的 `<think></think>`，思考已经结束，输出从第一个 token 起就是正式回答。

#### 3.2 从 prompt 末尾往前找

所以在解析第一个 delta 之前，vLLM 先从 prompt 末尾往前找这两个标记，看先遇到哪一个：

| 先遇到 | 说明 | 图中的例子 | 从哪个阶段开始 |
|---|---|---|---|
| `<think>` | 思考还没结束 | DeepSeek-R1-Distill | 推理阶段 |
| `</think>` | 思考已经结束 | Qwen3 关闭思考 | 工具阶段，输出直接是正文 |

Table: 从 prompt 末尾判断初始阶段

> [!NOTE] EngineCore 里也有一份 reasoning parser
>
> 同一个 `--reasoning-parser`，两个进程各有一份实例，看的是同一串 token：
>
> - API Server 里的那份决定文本进哪个字段；
> - EngineCore 里的那份决定这一步加不加输出约束。思考阶段通常不加，见[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html#4-reasoning-模式下的跳过)。
>
> 从 prompt 判断出的初始状态会随请求发给 EngineCore，两边又用同一个 `is_reasoning_end_streaming()` 找结束标记。所以约束开始生效的位置，和 `content` 开始的位置是同一个 token。

### 4. 流式切分：以 `deepseek_r1` 为例

一步来一个 token 时很简单：标记来之前都是思考，来之后都是正文，标记本身不进任何字段。

投机解码一步可能接受几个 token，结束标记就会夹在一个 delta 中间。例如 DeepSeek-R1-Distill 配 `deepseek_r1` 和 `hermes`，先思考，再说一句话，然后调用工具：

![结束标记夹在一步中间：句号进 reasoning，「我」进 content，之后的文本交给 tool parser](/img/in-post/tokens-to-response-output-parsing-reasoning-split.svg)

图按 v0.35.0 的 `parse_delta()` 推演。

**说明**：

- **第 2 步**：标记前后的文字分开，一个 chunk 里同时带 `reasoning` 和 `content` 两个字段。`reasoning_ended` 在这一步从假变真。
- **第 3 步起**：都交给 tool parser。它的累计文本从「我」算起，看不到前面的思考。
- **第 4 步**：`<tool_call>` 后面是哪个函数还不知道，先不发，见[第五章](#2-20-个-token-逐个看)。

> [!NOTE] `deepseek_r1` 怎样处理每一种情况
>
> 它比较「之前的 token」和「这一步的新 token」：
>
> | 之前的 token 里 | 本步新 token 里 | 本步发出 |
> |---|---|---|
> | 有 `<think>`，也有 `</think>` | — | 全部是 `content` |
> | 有 `<think>`，没有 `</think>` | 有 `</think>` | 标记前是 `reasoning`，标记后是 `content` |
> | 有 `<think>`，没有 `</think>` | 没有 `</think>` | 全部是 `reasoning` |
> | 没有 `<think>` | 有 `<think>` | 标记之间是 `reasoning`，`</think>` 之后是 `content` |
> | 没有 `<think>` | 没有 `<think>` | `</think>` 出现前都是 `reasoning`，之后是 `content` |
>
> Table: `deepseek_r1` 的 reasoning parser 怎样流式切分
>
> - **只有一个标记 token 时，什么都不发**。第 2、4 行只在一步有几个 token 时才用得上。
> - **最后一行是 `deepseek_r1` 自己改过的**。基类在这种情况下发 `content`；而 DeepSeek-R1-Distill 的 `<think>` 在 prompt 里，输出里看不到，所以要改成 `reasoning`。上图走的就是这一行。

### 5. 先切思考，再找工具

模型在思考里可能会写「我可以用 `<tool_call>` 查一下」，这不是真的调用。所以两个 parser 有先后：思考没结束时不找工具调用，结束之后才从那里开始找。

如果写到一半就到了 `max_tokens`，思考没有结束，响应里就可能只有 `reasoning`，`content` 是空的。这时要调大 `max_tokens`，或者关掉思考。

## 五、抠出工具调用

### 1. 打开工具解析

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

工具解析相关的参数：

| 参数 | 作用 | 默认值 |
|---|---|---|
| `--enable-auto-tool-choice` | 允许模型自己决定要不要调用工具。必须同时配 `--tool-call-parser`，否则启动报错 | 关 |
| `--tool-call-parser <名字>` | 选 tool parser | 无 |
| `--tool-parser-plugin` | 从一个 Python 文件注册自己写的 tool parser，之后就能用上一个参数选它 | 空 |
| 请求字段 `skip_special_tokens` | 还原文本时删不删特殊 token。`hermes` 在请求带工具时把它改成 `false` | `true` |

Table: 工具解析相关的启动参数和请求字段

### 2. 20 个 token 逐个看

#### 2.1 模型这一轮写了什么

假设模型对「那广州呢？」的回答是：

```text title="模型这一轮的输出（共 20 个 token）"
<tool_call>
{"name": "get_weather", "arguments": {"city": "广州"}}
</tool_call><|im_end|>
```

#### 2.2 每一步发什么

请求加了 `"stream": true`，每步来一个 token。`hermes` 每一步都重新看一遍 `<tool_call>` 之后累计的 JSON，做两件事：

- **找函数名**：`"name"` 的右引号到了没有，到了就发，只发一次；
- **找参数**：把 `"arguments":` 后面到目前为止的文字取出来，减去已经发过的，剩下的就是这一步要发的。

![hermes 逐个 token 处理一次工具调用](/img/in-post/tokens-to-response-output-parsing-tool-call-steps.svg)

**说明**：

1. **函数名（橙色）等完整了才发**。第 7 步只有 `get`，发出去客户端就会拿到一个错的名字。第 9 步右引号到了，名字确定，才一次发出；
2. **参数（蓝色）来多少发多少**。第 17 步取出的参数是 `{"city": "广州`，已经发过 `{"city": "`，所以这一步发「广州」。参数可能很长，例如一整段代码，等它写完再发就失去了流式的意义；
3. **代价是每一段都不是合法的 JSON**，客户端要自己拼接，拼完再解析；
4. **第 18 步要去掉一个括号**。这个 token 是 `"}}` 加一个换行，前一个 `}` 结束参数，后一个 `}` 结束外层，只有前一个属于参数。

#### 2.3 结束时的 `finish_reason`

第 20 步是停止 token，发一个空 delta，带上 `finish_reason`。模型本来是正常停下的（`stop`），因为出现过工具调用，改写成 `tool_calls`。点名一个函数时例外，仍然是 `stop`，见[第六章](#2-在采样时加约束)。

#### 2.4 调用之前先说了一句话

如果模型先说一句「我查一下。」再调用工具，这句话会先作为 `content` 发出。末尾可能是 `<tool_call>` 开头的部分同样要扣住，道理和 `stop` 字符串一样。

### 3. tool parser 要和模板配对

不同的模型用不同的格式调用工具，每种格式对应一个 tool parser：

| `--tool-call-parser` | 它认的格式 | 用在哪些模型 |
|---|---|---|
| `hermes` | `<tool_call>` 里放一个 JSON：`{"name": …, "arguments": …}` | Qwen2.5、Hermes 2 Pro |
| `llama3_json` | 一个或几个 JSON：`{"name": …, "parameters": …}` | Llama 3.1、3.2 |
| `pythonic` | Python 风格的调用列表：`[get_weather(city="广州")]` | 配 pythonic 模板的 Llama 3.2 等 |
| `deepseek_v3`、`qwen3_coder`、`kimi_k2` 等 | 各自模型专有的标记 | 名字对应的模型 |

Table: 几个常用 tool parser 认的格式

模型按模板教的格式写，tool parser 按自己认的格式找，两者不一致就找不到。例如给 Qwen2.5 配 `llama3_json`：服务能正常启动，请求也返回 200，但 `<tool_call>` 那段文本会原样出现在 `content` 里，`tool_calls` 是空的。

启动时能查出来的只有两类错误：

- parser 的名字不存在；
- parser 必需的 token 不在模型的词表里，例如给 Qwen2.5 配 `--reasoning-parser deepseek_r1`，它没有 `<think>` 这个 token。

### 4. 两种 parser 的写法

`hermes` 每来一个 token 都从头扫描一遍累计的文本。写法简单，但输出越长每一步越慢，参数是几千个 token 的代码时，会多花不少 CPU。

v0.35.0 里很多新模型的 parser 换成了一套统一的引擎（`vllm/parser/engine/`）：它是一个状态机，记住当前处在「思考」「正文」还是「工具参数」，新 token 到了接着往下走，不再回头扫描，而且思考和工具由同一个状态机处理。对使用者来说参数和结果都不变。

### 5. 工具由谁执行

解析出 `tool_calls`，vLLM 的工作就结束了。执行工具是客户端（通常是 Agent）的事：它拿到函数名和参数，自己去调用，再把结果作为一条 `tool` 消息，连同前面的对话发一次新请求。

> [!NOTE] 例外：Responses API 可以让 vLLM 自己调工具
>
> 用 Responses API，并且启动时加了 `--tool-server <host:port>`，API Server 就自己通过 MCP 调用工具，把结果接到对话后面，再向引擎发下一次生成，直到模型不再要求调用工具。使用时注意：
>
> - **默认不开**。不加这个参数，工具一律交回客户端。
> - **目前主要用于 gpt-oss**（Harmony 格式）。其他模型走这条路的代码还在开发中，要用环境变量 `VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT` 打开。
> - **调用工具的是 API Server 进程**。对 EngineCore 来说，每一轮都是一个普通的新请求。

### 6. 流结束时和非流式请求

前面讲的都是流式请求中间的一步。还有两种情况：

- **流结束时**：最后一个 delta 里有工具调用，已经解析出来、还没发出去的参数在这里补齐。
- **非流式请求**：不走 `parse_delta()`。生成结束后对全文调用一次 `Parser.parse()`，同样是先切思考、再找工具调用。

> [!NOTE] 思考没写完就被截断
>
> 思考还没写完就到了 `max_tokens`，少数 reasoning parser 会把已有的文本补发为 `content`。`deepseek_r1` 不补，这时只有 `reasoning`，没有 `content`。

## 六、格式写坏了怎么办

### 1. 同一段坏输出，流式和非流式结果不同

tool parser 只能从模型写好的文本里找，不能替模型改。假设模型少写了最后一个括号：

```text title="少了外层右括号的输出"
<tool_call>
{"name": "get_weather", "arguments": {"city": "广州"}
</tool_call>
```

把它交给 `hermes`，两种请求得到的结果是：

| 请求方式 | tool parser 怎样处理 | 客户端得到 |
|---|---|---|
| **非流式** | 对完整文本解析一次，JSON 不合法 | `tool_calls` 为空，整段文本原样放进 `content` |
| **流式** | 看到坏处之前，函数名和参数已经发出去了 | `tool_calls` 里有 `get_weather` 和 `{"city": "广州"}`，`finish_reason` 是 `tool_calls` |

Table: 少一个右括号时两种请求的结果

两种都返回 200，没有任何报错。这个例子里流式的结果碰巧能用；如果坏在参数中间，流式客户端拼出来的就是半截 JSON。所以客户端拿到参数后，要先检查能不能解析，再检查字段对不对。

### 2. 在采样时加约束

#### 2.1 约束是什么，由谁加上

要从根上避免写坏，就要在模型**选 token 的时候**限制它：每一步只允许选符合格式的 token。这叫**约束解码**。

加不加约束，由 `Parser.adjust_request()` 在请求进引擎之前决定。它看两样东西：请求的 `tool_choice`，还有工具上的 `strict` 字段（`strict: true` 写在工具的 `function` 里）。引擎收到约束后，把它编译成 grammar，每一步算出一张 bitmask，盖掉不合法的 token。怎样实现、花多少代价，见[《输出形态的扩展》](/output-shapes-sampling-and-structured-output.html#四结构化输出每步一张掩码)。

接着看上一节少写括号的例子。模型写到「广州」，下一个 token 有几个候选：

![写完「广州」之后，不加约束选中少一个括号的 token，加约束后它被盖掉，选中带两个括号的 token](/img/in-post/tokens-to-response-output-parsing-constraint-pick.svg)

**说明**：

- **不加约束时**，`"}` 加换行分数最高，被选中。它只结束了参数，外层还差一个 `}`，后面就写坏了。
- **加约束以后**，grammar 知道外层还没结束，这个 token 不合法，分数盖成负无穷。剩下的里面选最高的，正好是带两个括号的那个。
- **「市」也合法**。约束只管格式，城市名写什么它不管。

#### 2.2 约束的两种写法

- **structural tag**：约束成模型原来的格式。tool parser 支持时默认用它，例如 `hermes`、`llama3_json`、`deepseek_v3`。
- **JSON schema**：约束成一种通用格式，和模板教的无关。tool parser 不支持 structural tag 时用它，例如 `pythonic`；或者设了环境变量 `VLLM_ENFORCE_STRICT_TOOL_CALLING=0`。

同一次 `get_weather` 调用，两种写法分别要求模型写成这样：

![structural tag 与 JSON schema 两种写法各约束哪一段：灰色是固定的文字，蓝色是参数，白色可以自由写](/img/in-post/tokens-to-response-output-parsing-constraint-forms.svg)

**说明**：

- **structural tag 更贴近模型学过的格式**，而且支持 `auto`：前面的文字自由写，一旦写出 `<tool_call>`，后面就必须是合法的调用。
- **JSON schema 只用于 `required` 和点名函数**。用这种写法时 `auto` 加不了约束，标了 `strict` 也没有用。
- **蓝色的参数约束到什么程度，两种写法不同**。structural tag 要看工具标没标 `strict`：标了，按工具的参数 schema 约束；没标，只要是合法的 JSON。JSON schema 总是按工具的参数 schema 约束。
- **灰色的固定部分，`hermes` 允许两种**：`<tool_call>` 后面换行，或者不换行。图中画的是换行的。

#### 2.3 各种 `tool_choice` 能保证什么

以 `hermes` 为例，各种 `tool_choice` 能保证什么，结束时 `finish_reason` 是什么：

| `tool_choice` | 一定会调用工具吗 | 调用格式和函数名 | 参数符合 schema | 正常结束时的 `finish_reason` |
|---|---|---|---|---|
| `none` | 不会，也不解析 | — | — | `stop` |
| `auto`，没有工具标 `strict` | 模型自己决定 | 不保证（见下） | 不保证 | 有调用时 `tool_calls`，没有时 `stop` |
| `auto`，工具标了 `strict` | 模型自己决定 | 保证 | 保证 | 有调用时 `tool_calls`，没有时 `stop` |
| `required` | 至少一次 | 保证 | 标了 `strict` 才保证 | `tool_calls` |
| 点名一个函数 | 恰好一次 | 保证 | 标了 `strict` 才保证 | **`stop`** |

Table: `tool_choice` 与 `strict` 各能保证什么，以及 `finish_reason`

**说明**：

- **点名一个函数时，`finish_reason` 是 `stop`**。这是 OpenAI 的约定，vLLM 照做。客户端如果只在 `finish_reason == "tool_calls"` 时才执行工具，点名函数的调用就会被漏掉。要看 `tool_calls` 里有没有内容；
- **默认是第二行，什么都不保证**。带了工具而不写 `tool_choice`，就是 `auto`；
- **`auto` 也有一种情况能保证格式**：请求带了 `parallel_tool_calls: false`，而且没有同时要求 `response_format`。要限制「只调一次」，vLLM 就得约束调用的格式，所以格式和函数名有保证，参数仍然不保证；
- **`required` 不等于参数正确**。没有 `strict` 时，参数是合法的 JSON，但可能缺字段、类型不对；
- **保证只对写完的输出成立**。到了 `max_tokens` 被截断，仍然会得到半截 JSON，这时 `finish_reason` 是 `length`；
- **约束管格式，不管内容**。城市写成「广洲」，它一样放行。

#### 2.4 在服务端统一加约束，以及代价

改不了客户端时，可以在服务端统一加：`--tool-strict-level function` 保证所有带工具的请求格式正确，`parameter` 再加上参数符合 schema。

约束不是免费的：第一次遇到一组新工具要先编译 grammar，首个 token 会晚一些；之后每一步也要在 CPU 上算一张 bitmask。

### 3. 和 JSON 输出格式一起用

请求还可以用 `response_format` 要求正文符合一个 JSON schema。它和工具同时出现时：

| `tool_choice` | 结果 |
|---|---|
| `auto`，格式约束已生效（`strict` 或 `--tool-strict-level`） | 两者都有效：要么是合法的工具调用，要么是符合 schema 的正文 |
| `auto`，没有加约束 | 只有正文的 schema 生效，模型就写不出 `<tool_call>` 了 |
| `required`，或点名一个函数 | 工具优先，正文的 schema 被忽略，服务端日志有一条警告 |

Table: 工具调用与 JSON 输出格式同时出现时的结果

会返回 400 的是另一种写法：不用 `response_format`，而是用 vLLM 自己的 `structured_outputs` 字段（`json`、`regex`、`choice` 等），同时又点名一个函数。

智能体常见的需求是「中间调工具，最后给一份 JSON」，对应第一行：给工具标上 `strict`，再设 `response_format`。

## 七、本文小结

- **谁来处理**：都在 API Server 进程里。`output_handler()` 把所有请求的 token 还原成文本，每个请求一个 `generate()` 解析并发送。
- **什么时候不发**：半个字、可能是 `stop` 字符串的末尾、不完整的函数名，都要等到能确定时才发。所以 chunk 数和 token 数对不上。
- **怎样切字段**：reasoning parser 先按 `</think>` 的 token id 切出思考，初始状态要看 prompt 末尾；之后 tool parser 再找工具调用。
- **怎样保证格式**：tool parser 必须和模板教的格式一致。默认的 `auto` 不保证格式；`strict` 才能保证参数符合 schema，代价是约束解码的开销。
- **怎样判断有没有调用**：看 `tool_calls` 里有没有内容，不要只看 `finish_reason`。点名函数时它是 `stop`。

## 八、自测

1. 客户端设了 `"stop": ["Observation:"]`（12 个字符）。流式输出时，末尾始终会扣住多少个字符？为什么不能扣得更少？

   <details markdown="1"><summary>答案</summary>

   扣住 11 个，也就是长度减 1。最坏的情况是前 11 个字符已经到了、只差最后一个冒号，这时还不能确定是不是 `stop` 字符串；少扣一个，它的开头就可能漏给客户端。

   </details>

2. 某一步引擎给出了一个新 token，客户端却什么都没有收到。举出三种可能的原因。

   <details markdown="1"><summary>答案</summary>

   例如：这个 token 只是一个字的前几个字节；它的文本正好在 `stop` 字符串的扣留范围里；它是函数名的一部分，右引号还没到；它是 `</think>` 或 `<tool_call>` 这样的标记；客户端收得慢，它在 `RequestOutputCollector` 里等着和后面的合并。

   </details>

3. 图里第 13 到 18 步发出六段参数，单独拿出一段能用 `json.loads` 解析吗？客户端应该怎么做？

   <details markdown="1"><summary>答案</summary>

   六段里没有一段是完整的参数，要按顺序拼成 `{"city": "广州"}` 再解析。拼完还要检查解析是否成功：`auto` 不保证格式，被 `max_tokens` 截断时也会不完整。

   </details>

4. DeepSeek-R1-Distill 的输出里只有 `</think>`，没有 `<think>`。vLLM 怎么知道开头那段是思考？

   <details markdown="1"><summary>答案</summary>

   看 prompt。它的模板在 prompt 末尾写了 `<think>`。vLLM 从 prompt 末尾往前找，先遇到 `<think>`，就知道思考还没结束，于是 `</think>` 之前的输出都进 `reasoning`。

   </details>

5. 一个服务用 `tool_choice="required"`，工具的参数 `city` 是必填的。客户端仍然偶尔收到没有 `city` 的调用，为什么？怎么改？

   <details markdown="1"><summary>答案</summary>

   `required` 只保证调用格式、函数名和 JSON 合法，不保证参数符合 schema。给工具加上 `strict: true`，或者在服务端设 `--tool-strict-level parameter`。

   </details>

[^q0]: 引擎每步把所有请求的新 token id 打包，经 ZMQ 发给 API Server 进程。那里有一个全局的 `output_handler()` 协程，把 token 还原成文本、检查 `stop` 字符串，放进每个请求自己的 `RequestOutputCollector`；每个请求再有一个 `generate()` 协程，取出文本、经 reasoning parser 和 tool parser 切成字段、写成 SSE 发给客户端。客户端收得慢时，没取走的文本会合并，所以一个 chunk 不一定对应一个 token。详见[第二章](#二一个-token-怎样回到客户端)。
[^q1]: 逐个 token 增量还原。三种情况不能马上发：一个字的字节分在几个 token 里，凑齐才发，例如 🧧 是两个 token；设了 `stop` 字符串时，末尾始终扣住「最长的长度减 1」个字；停止 token 只触发结束，不进文本。详见[第三章](#三从-token-到文本)。
[^q2]: 先切思考，再找工具。reasoning parser 按 token id 找 `</think>`，之前的进 `reasoning`；思考是否已经开始或结束，要从 prompt 末尾判断。之后的文本交给 tool parser，例如 `hermes` 从 `<tool_call>` 里取出函数名和参数，函数名完整了才发，参数来多少发多少；其余是 `content`。tool parser 认的格式必须和模板教的一致。详见[第四章](#四切出思考过程)、[第五章](#五抠出工具调用)。
[^q3]: 不报错，返回 200。少一个括号时，非流式请求的 `tool_calls` 为空、整段文本进 `content`；流式请求可能已经把函数名和参数发出去了。要保证格式，就在采样时加约束：`required` 和点名函数保证调用格式，工具标 `strict: true`（或服务端设 `--tool-strict-level parameter`）才保证参数符合 schema。约束写成 structural tag 或 JSON schema，在进引擎前加好。被 `max_tokens` 截断时仍会不完整。详见[第六章](#六格式写坏了怎么办)。
