---
layout: post
series: evals-and-observability
title: "评测、可观测与可追溯（05）：trace——span、OpenTelemetry GenAI 语义约定与工具选择"
subtitle: "Tracing: Spans, the OpenTelemetry GenAI Semantic Conventions and Tooling"
tags: [AI, LLM, AI-Application, Observability, OpenTelemetry, Tracing]
catalog: true
date: 2026-11-21
---

前四篇讲评测，后两篇讲可观测与可追溯。trace 是它们的数据源：评测集从 trace 里采、bad case 带 trace id、门禁的逐条 diff 要能打开那一条的完整轨迹、供应商静默升级要从 trace 的指标里看出来。这一篇讲 trace **记什么、怎么组织、按什么约定、用什么工具、敏感数据与成本怎么处理**，以及怎么从 trace 得到面板与告警的指标。

OpenTelemetry 的 GenAI 语义约定让各家可观测工具共享一种 trace 形状——但到 2026 年中它**全部仍是 Development 状态**（没有一个 `gen_ai.*` 的 span、事件、指标、属性标为 Stable），2026 年 6 月刚从核心仓库迁入独立的 `semantic-conventions-genai`，属性名在版本间会变（`gen_ai.system` → `gen_ai.provider.name`），主流框架同时发出几代属性。"用标准"的正确姿势是：按约定打点、钉住版本、把改名当破坏性变更、在后端归一。

本篇要回答的核心问题是：

> **trace 记什么、怎么组织成三级树，每种 span 的属性是什么？[^q0] OpenTelemetry GenAI 语义约定的现状与正确用法是什么？[^q1] 工具怎么选、要不要自建，敏感数据、采样与成本怎么处理？[^q2] 面板和告警的指标怎么从 trace 里来，采样过的 trace 能不能直接拿来数？[^q3]**

## 一、总览

本篇按一条 trace 从产生到落库的顺序组织。下面第 1 节先给出 trace 的形状：会话、任务、span 三级树。第二、三章讲打点：每种 span 记什么属性，按 OpenTelemetry GenAI 约定怎么命名；第四、五章讲落库：送进哪种工具或自建后端，敏感数据、采样、保留与成本怎么处理；第六章讲用：从落库的 span 派生指标，画成面板、配上告警。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先定每种 span 记什么、按 OTel GenAI 约定命名，再定送进哪个后端、哪些内容留多久
flowchart TB
    subgraph GI["打点：记什么、怎么命名（第二、三章）"]
        direction TB
        C2["<b>每种 span 记什么（第二章）</b><br/>• 模型调用、工具调用、检索<br/>• 事件、会话与任务、子 agent<br/>• 手搓一棵 span 树"]
        C3["<b>OpenTelemetry GenAI 语义约定（第三章）</b><br/>• gen_ai.* 的 span、事件、指标、属性<br/>• 2026 年全部仍是 Development<br/>• 钉版本、改名当破坏性变更"]
        C2 -- "属性按什么名字记" --> C3
    end
    subgraph GS["落库：送到哪、留多少（第四、五章）"]
        direction TB
        C4["<b>工具与自建（第四章）</b><br/>• Langfuse、Phoenix、Braintrust 等候选<br/>• 自建的最小集<br/>• trace 是会话日志的可观测投影"]
        C5["<b>敏感数据、采样、保留与成本（第五章）</b><br/>• 分级、脱敏、访问控制<br/>• 元数据全量，内容按比例，bad case 全量<br/>• 内容进对象存储"]
        C4 -- "存进去的数据要管" --> C5
    end
    C6["<b>从 trace 到指标、面板与告警（第六章）</b><br/>• 从 span 元数据派生指标，按版本标签切<br/>• 采样 trace 不能直接计数，按权重回推<br/>• 阈值告警、变化告警，连回 bad case"]
    C3 -- "按约定打的点送进后端" --> C4
    C5 -- "元数据全量、内容采样：指标从哪算" --> C6
    classDef inst fill:#e3f2fd,stroke:#1565c0
    classDef store fill:#fff3e0,stroke:#b45309
    classDef use fill:#eefaf0,stroke:#4d9a5c
    class C2,C3 inst
    class C4,C5 store
    class C6 use
```

**说明**：

- **打点 ① 每种 span 记什么**：模型调用记完整输入输出、五项 usage、快照、effort、stop_reason 与 TTFT；工具、检索、事件、会话与子 agent 各有自己的属性，缺一项就有一件事做不了；几十行代码手搓一棵 span 树，能看清这些记录怎么挂成树（[第二章](#二每种-span-记什么)）。
- **打点 ② OpenTelemetry GenAI 语义约定**：约定让各家后端读同一种 trace，但它全部仍是 Development，属性会改名；按约定打点、钉版本、在 Collector 里归一，业务属性放 `app.*`（[第三章](#三opentelemetry-genai-语义约定)）。
- **落库 ① 工具与自建**：按评测闭环、自托管、成本、技术栈选工具，或用 OTel SDK + Collector + 存储 + 面板自建；trace 从会话日志导出，不另写一套（[第四章](#四工具与自建)）。
- **落库 ② 敏感数据、采样、保留与成本**：元数据全量长保留，内容按比例采样、脱敏、短保留，bad case 的内容全量必存（[第五章](#五敏感数据采样保留与成本)）。
- **从 trace 到指标、面板与告警**：成本、TTFT、截断率等指标从全量元数据派生，按 `gen_ai.response.model` 与 prompt 版本切开才看得出谁变了；存了内容的 trace 偏向 bad case，不能直接计数；告警连回 trace 与 bad case 队列（[第六章](#六从-trace-到指标面板与告警)）。

### 1. 三级树

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：trace 的三级树：会话 → 任务 / 轮次 → 模型调用 / 工具调用 / 检索 span
flowchart TB
    T["<b>会话 span（session）= 一条 trace 的根</b><br/>• trace_id<br/>• 用户<br/>• prompt 版本<br/>• 模型快照<br/>• 总成本"]
    T --> S1["任务 / 轮次 span：第 1 轮"] & S2["任务 / 轮次 span：第 2 轮"] & S3["任务 / 轮次 span：第 k 轮"]
    S2 --> M["<b>模型调用 span</b><br/>• 完整输入（或可重建的引用）、输出<br/>• usage 五项<br/>• effort<br/>• TTFT<br/>• stop_reason"]
    S2 --> TO["<b>工具调用 span</b><br/>• 名称<br/>• 参数<br/>• 结果引用<br/>• 耗时<br/>• 沙箱决定<br/>• 审批人与时间"]
    S2 --> RT["<b>检索 span</b><br/>• 改写前后的查询<br/>• 过滤条件<br/>• 两路候选<br/>• RRF / rerank 排序<br/>• 最终块 id"]
    M & TO & RT -. "评测集从这里采；bad case 带 trace_id；<br/>供应商静默升级从指标曲线看出来" .-> U["下游用途"]

```


```text title="三级 span 树"
会话 span（session）
  属性：用户 / 租户 · 模型版本 · prompt 版本 · 工具集版本
        检索配置 · harness 版本 · 权限档 · 开始 / 结束 · 总成本
  └─ 任务 / 轮次 span（turn）
       属性：用户输入 · 最终输出 · 状态 · 成本 · 时长 · 反馈
       ├─ 模型调用 span（gen_ai chat）
       │    完整输入（或引用）· 输出 · usage 五项 · effort
       │    stop_reason · TTFT · 总时长 · 错误
       ├─ 工具调用 span（execute_tool）
       │    名称 · 参数 · 结果（或卸载引用）· 耗时
       │    沙箱 · 审批 · 错误 · 幂等 id
       ├─ 检索 span（retrieval）
       │    查询 · 过滤 · 候选与分数 · rerank 前后 · 块 id
       ├─ 事件：压缩 · 卸载 · 卫士 · 审批 · 决策点
       └─ 链接：子会话 id（子 agent）
```

### 2. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、每种 span 记什么](#二每种-span-记什么) | 模型调用、工具调用、检索、事件、会话与任务、子 agent、手搓一棵 span 树 |
| [三、OpenTelemetry GenAI 语义约定](#三opentelemetry-genai-语义约定) | OpenTelemetry GenAI 约定的内容与现状 |
| [四、工具与自建](#四工具与自建) | 候选、自建的最小集、与会话日志的关系 |
| [五、敏感数据、采样、保留与成本](#五敏感数据采样保留与成本) | 敏感数据、采样、成本 |
| [六、从 trace 到指标、面板与告警](#六从-trace-到指标面板与告警) | 派生指标、按版本标签切、采样 trace 不能直接计数、面板、告警 |
| [七、本文小结](#七本文小结) | 要点回顾、落地顺序 |
| [八、自测](#八自测) | 6 道题 |

Table: 本文的章节安排

## 二、每种 span 记什么

### 1. 模型调用

最重要的 span。记**完整的输入**（系统提示、工具定义、历史、当前输入——或一个能重建它的引用：prompt 版本 + 历史事件 id，避免每条 trace 重复存几十 KB）、**完整输出**（文本、工具调用、思考块——《模型作为组件》的[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)的推理状态要原样保留才能重放）、`usage`（输入 / 输出 / 缓存读 / 缓存写 / 推理 token——《模型作为组件》的[《成本与延迟的账》](/token-cost-and-latency-ledger-for-llm-applications.html)的五项成本）、模型 id 与快照、effort、temperature、`stop_reason`、TTFT 与总时长、错误类型与重试次数、请求 id（供应商侧的，报障用）。没有完整输入输出的 trace 无法做录制回放与 bad case 复现（[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)）。

### 2. 工具调用

名称、参数、结果（大结果卸载后存引用与摘要——《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)）、耗时、沙箱类型与拒绝、审批请求与决定（谁、何时）、幂等 id、错误。工具 span 是《工具、Agent 与 harness》的[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)安全事件的来源（越权尝试、沙箱拒绝计数）。

### 3. 检索

查询（改写前后）、过滤条件（含权限）、两路候选与分数、RRF（reciprocal rank fusion，按排名倒数合并两路检索结果） 后排序、rerank 后排序、最终进上下文的块 id、零结果标记——《检索与知识接入》的[《检索评测与运营》](/retrieval-evaluation-and-operations.html)的三个数字要从这里算。

### 4. 事件

压缩（触发原因、压缩前后 token、摘要或 blob 引用）、卸载（什么被卸载到哪）、卫士触发（哪个、动作）、审批（请求、`justification`、决定）、决策点（选了哪个工具与为什么、终止原因、权限判定、预算余量——[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)）。事件挂在 turn span 上，带时间戳。

### 5. 会话与任务

会话级记**版本六元组**（评测的六元组在生产里的对应：prompt、模型快照、工具集、检索配置、harness 版本、权限档）——没有它们，[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)里的版本 diff 与[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)里的 A/B 归因都做不了。任务级记最终状态与用户反馈（《可追溯》里的反馈绑定落在这里）。

### 6. 子 agent

子会话是独立的树，父会话的事件里记子会话 id，子会话记父 id——trace 成为森林，《工具、Agent 与 harness》的[《多 agent》](/multi-agent-orchestration-handoff-and-a2a.html)的树状追溯靠这两个引用。

```mermaid
%% 图：一条模型调用 span 的完整属性与它们各服务于谁——完整输入输出（或可重建的引用）服务录制回放与 bad case 复现；五项 usage 服务成本分析；模型快照与 effort 服务版本 diff 与 A/B 归因；stop_reason 与 TTFT 服务截断率与延迟排查；请求 id 服务向供应商报障；缺任何一项就有一件事做不了
flowchart LR
    S["<b>模型调用 span</b><br/>gen_ai chat claude-sonnet-5"]
    S --> A1["<b>输入与输出</b><br/>• 完整输入（或 prompt 版本 + 历史事件 id）<br/>• 完整输出含思考块"] --> U1["录制回放 · bad case 复现 · 非确定性定位"]
    S --> A2["usage 五项：输入 · 输出 · 缓存读 · 缓存写 · 推理"] --> U2["成本核对 · 命中率 · 思考占比"]
    S --> A3["模型 id + 快照 · effort · temperature"] --> U3["版本 diff · A/B 归因 · 静默升级检测"]
    S --> A4["stop_reason · TTFT · 总时长 · 重试次数 · 错误类型"] --> U4["截断率 · 延迟分段排查 · 错误分类"]
    S --> A5["供应商请求 id"] --> U5["报障 · 账单争议"]
    classDef s fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef a fill:#fff7e0,stroke:#c98a00,color:#222
    classDef u fill:#eefaf0,stroke:#4d9a5c,color:#222
    class S s
    class A1,A2,A3,A4,A5 a
    class U1,U2,U3,U4,U5 u
```

### 7. 手搓一棵 span 树

接 SDK 之前先看清 trace 记的是什么：每一步一条记录，带名字、父节点、耗时和属性。属性名用的是 OpenTelemetry GenAI 语义约定里的键（[第三章](#三opentelemetry-genai-语义约定)；约定仍在 Development 阶段，接入前核对当前版本）：

```python title="一个 with 语句一条 span：agent 调用、模型调用、工具执行"
import contextlib
import json

clock_ms = 0          # 手动推进的时钟，代替真实耗时；接到真实系统时换成 time.perf_counter()

spans, stack = [], []


@contextlib.contextmanager
def span(name: str, **attributes):
    record = {"name": name, "parent": stack[-1] if stack else None,
              "attributes": attributes, "order": len(spans) + len(stack)}
    stack.append(name)
    start = clock_ms
    try:
        yield record                                  # 调用方可以在结束前补属性，比如 token 数
    finally:
        record["ms"] = clock_ms - start
        stack.pop()
        spans.append(record)


CHAT = {"gen_ai.operation.name": "chat", "gen_ai.request.model": "your-model"}
IN, OUT = "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"

with span("invoke_agent refund-bot", **{"gen_ai.operation.name": "invoke_agent"}):
    with span("chat", **CHAT) as s:
        clock_ms += 1200                              # 这里是模型调用
        s["attributes"].update({IN: 1820, OUT: 64})
    with span("execute_tool lookup_order", **{"gen_ai.operation.name": "execute_tool"}):
        clock_ms += 80                                # 这里是工具执行
    with span("chat", **CHAT) as s:
        clock_ms += 2100
        s["attributes"].update({IN: 1990, OUT: 120})

for record in sorted(spans, key=lambda r: r["order"]):
    indent = "" if record["parent"] is None else "  "
    tokens = {k.split(".")[-1]: v for k, v in record["attributes"].items() if "usage" in k}
    usage = json.dumps(tokens) if tokens else ""
    print(f"{indent}{record['name']}  {record['ms']} ms  {usage}".rstrip())
```

```text title="运行输出（Python 3.12，只用标准库）"
invoke_agent refund-bot  3380 ms
  chat  1200 ms  {"input_tokens": 1820, "output_tokens": 64}
  execute_tool lookup_order  80 ms
  chat  2100 ms  {"input_tokens": 1990, "output_tokens": 120}
```

一次 agent 调用拆成了两次模型调用加一次工具执行，每一段的耗时和 token 数都在；多数排障要回答的就是「时间和钱花在哪一步」。时间用手动推进的时钟代替，所以输出是确定的；换成真实时钟、把 `spans` 交给 OpenTelemetry 的导出器，就是真正的 trace。

## 三、OpenTelemetry GenAI 语义约定

### 1. 是什么

OpenTelemetry 为 GenAI 定义的一组 span、事件、指标与属性的命名约定（`gen_ai.*`），让 Langfuse、Phoenix、Datadog、Honeycomb 等后端理解同一种 trace。核心内容：

| 元素 | 约定 |
|---|---|
| span 名 | `{gen_ai.operation.name} {gen_ai.request.model}`，如 `chat gpt-5.6` |
| 操作 | `chat`、`generate_content`、`text_completion`、`embeddings`、`execute_tool`、`invoke_agent`、`create_agent`、检索、记忆 |
| 提供方 | `gen_ai.provider.name`（`openai`、`anthropic`、`gcp.vertex_ai`…）——它是"提供方专属属性风味"的判别器 |
| 请求 | `gen_ai.request.model`、`temperature`、`max_tokens`、`top_p`… |
| 响应 | `gen_ai.response.model`、`id`、`finish_reasons` |
| 用量 | `gen_ai.usage.input_tokens`、`output_tokens`，2026 年加入缓存 token 与推理 token 字段 |
| agent | `gen_ai.agent.id` / `name` / `description` / `version`（2026-02 加） |
| 工具 | `gen_ai.tool.name`、`call.id`、参数与结果（可选，敏感） |
| 内容 | 输入输出消息作为事件或属性，有 JSON schema；默认可关（敏感） |
| 指标 | 操作时长、token 用量、TTFT、流式延迟（2026-04 加） |

Table: OpenTelemetry GenAI 语义约定的元素

### 2. 2026 年的现状

| 事实 | 含义 |
|---|---|
| 约定迁入独立仓库 `open-telemetry/semantic-conventions-genai`；核心仓库 v1.42.0（2026-06）弃用并移走全部 GenAI 内容，之后的版本只保留标为 deprecated 的旧定义 | 权威来源变了；旧文档页是指向新家的指针 |
| **所有 GenAI 专属的 span / 事件 / 指标 / 属性仍是 Development，没有一个 Stable**（共享的核心属性如 `error.type`、`server.address` 是 Stable） | 名字会变；不要把它当成已定型的接口 |
| 属性改名：`gen_ai.system` → `gen_ai.provider.name`<br/>`invoke_agent` 拆成 client / internal 两种 span（v1.41.0）<br/>`execute_tool` 命名收紧 | 框架混发几代属性；后端要归一 |
| `OTEL_SEMCONV_STABILITY_OPT_IN` 环境变量 | 在 v1.36.0 及更早的旧约定与最新实验版（`gen_ai_latest_experimental`）之间切换 |
| span 从单次模型调用扩展到整个 agent 循环：`invoke_agent`、`execute_tool`、`plan`、检索、记忆家族 | OTel 在标准化 agent trace，不只是模型调用 |
| Arize 在接收端把 `gen_ai.*` span 按 `gen_ai.operation.name` 映射成 OpenInference（另一套基于 OTel 的约定）的 span kind；Langfuse Python SDK v3 基于 OTel 构建 | "方言之争"基本结束，线格式共享 |

Table: GenAI 约定 2026 年的现状

### 3. 正确用法

- **按约定打点**：用 `gen_ai.*` 命名而不是自创——换后端、接第三方工具时零成本。
- **钉版本**：`OTEL_SEMCONV_STABILITY_OPT_IN` 明确；框架升级时检查属性名变化。
- **改名当破坏性变更**：面板、告警、评测集的采样查询都依赖属性名；一次静默改名让面板全空。
- **后端归一**：框架发几代属性时在 Collector 或后端做映射（`gen_ai.system` → `gen_ai.provider.name`）。
- **业务属性用自己的命名空间**（`app.*`）：prompt 版本、工具集版本、权限档、评测集 id 这些约定里没有的东西，别塞进 `gen_ai.*`。

> [!NOTE] 后端经验参照：GenAI 语义约定之于 HTTP 与数据库的语义约定
> 用法一样：给 HTTP、数据库调用打点时按 OTel 的 http、db 约定命名，换 APM 后端面板照样能用；GenAI span 也按约定命名，业务字段放自己的命名空间。对不上的有两处：HTTP 与数据库约定的核心属性已经 Stable，GenAI 约定全部还是 Development，改名要当破坏性变更处理；一条模型调用 span 带几十 KB 的输入输出、可能含个人信息，内容要和元数据分开采样、脱敏和保留，HTTP span 通常不带请求体。

```mermaid
%% 图：按 OTel GenAI 约定打点的价值——应用用 gen_ai.* 命名（gen_ai.provider.name · gen_ai.request.model · gen_ai.usage.*），业务属性放 app.*（prompt 版本、工具集版本、权限档）；经 Collector 做几代属性名的归一（gen_ai.system → gen_ai.provider.name），任何理解约定的后端（Langfuse · Phoenix · Datadog · 自建 ClickHouse + Grafana）都能读同一份 trace；换后端零成本
flowchart TB
    APP["<b>应用打点</b><br/>• gen_ai.provider.name = anthropic<br/>• gen_ai.request.model = claude-sonnet-5<br/>• gen_ai.usage.input_tokens、cache_read、reasoning<br/>• app.prompt_version = v12<br/>• app.toolset = v4"] --> COL["<b>OTel Collector</b><br/>• 归一：gen_ai.system → gen_ai.provider.name<br/>• 脱敏<br/>• 尾采样<br/>• 路由"]
    COL --> B1["Langfuse"]
    COL --> B2["<b>Arize Phoenix</b><br/>（OpenInference）"]
    COL --> B3["Datadog / Honeycomb"]
    COL --> B4["自建：ClickHouse + 对象存储 + Grafana"]
    N["<b>约定全部还是 Development</b><br/>• 钉 OTEL_SEMCONV_STABILITY_OPT_IN<br/>• 改名当破坏性变更"] -.-> APP
    classDef app fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef col fill:#fff7e0,stroke:#c98a00,color:#222
    classDef be fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef n fill:#fdecea,stroke:#c0392b,color:#222
    class APP app
    class COL col
    class B1,B2,B3,B4 be
    class N n
```

## 四、工具与自建

### 1. 候选

| 工具 | 特点 | 适合 |
|---|---|---|
| Langfuse | 开源可自托管<br/>Python SDK v3 基于 OTel<br/>trace + prompt 管理（《Prompt 与上下文工程》的[《prompt 当代码管》](/prompts-as-code-versioning-evals-and-context-vs-retrieval.html)）+ 评测运行 + 数据集 | 想要 trace、prompt、评测在一处；自托管需求 |
| LangSmith | LangChain 栈原生；trace、评测、数据集、playground | LangChain / LangGraph 用户 |
| Arize Phoenix | 开源<br/>OpenInference 约定<br/>评测与 embedding 可视化 | 严谨的评测与可视化；自托管 |
| Braintrust | trace 到评测的闭环（从 trace 一键建用例、跑评测、比版本） | 评测驱动的团队 |
| Helicone | 网关式接入（改 base URL 即可） | 最低接入成本、以成本监控为主 |
| Datadog / Honeycomb / New Relic 的 LLM 模块 | 与既有 APM 一体 | 已有这些 APM、想统一面板 |

Table: 可观测工具候选

选法：与**评测的集成**（trace → 用例 → 评测 → diff 的闭环是这一层的核心工作流）、**自托管**（敏感数据不出域）、**成本**（按 trace 量计费的在大流量下贵）、**栈**（框架原生的省接入）。多数团队从 Langfuse / Phoenix 一类开源起步。

### 2. 自建的最小集

OTel SDK 打点（按 `gen_ai.*`）→ Collector → 存储（ClickHouse / 对象存储 + 索引）→ 查询与面板（Grafana）。加：完整输入输出的存储（对象存储 + 引用）、评测集采样的查询、bad case 队列（[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)）。自建的理由通常是数据合规与规模成本；代价是评测闭环要自己拼。

### 3. 与会话日志的关系

《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)的事件溯源会话日志已经含了 trace 的大部分内容——它是运行时的状态；trace 是它的**可观测投影**。两者可以一份数据两种视图（从日志导出 span），不要维护两套。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：会话日志与 trace 是一份数据的两种视图——运行时写 append-only 的事件日志（它是状态：恢复、重放、分叉靠它）；一个导出器把日志事件映射成 OTel span 与事件（模型调用事件 → gen_ai chat span，工具事件 → execute_tool span，压缩 / 审批 / 卫士 → span 事件），送进可观测后端做面板、告警、评测采样；不要让 agent 循环各写一份
flowchart TB
    LOOP["agent 循环"] -->|"每步追加"| LOG["<b>会话日志（事件溯源）</b><br/>状态本身：恢复 · 重放 · 分叉"]
    LOG --> EXP["<b>导出器：事件 → span</b><br/>• 模型输出事件 → gen_ai chat span<br/>• 工具事件 → execute_tool span<br/>• 压缩 / 审批 / 卫士 → span 事件<br/>• 子会话 id → span 链接"]
    EXP --> TR["<b>trace 后端</b><br/>可观测投影：面板 · 告警 · 评测采样 · bad case 队列"]
    X["<b>✗ 循环里另写一套 trace 埋点</b><br/>• 两份数据<br/>• 两处漂移"] -.-> LOOP
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    classDef log fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class LOOP,EXP n
    class LOG log
    class TR ok
    class X bad
```

## 五、敏感数据、采样、保留与成本

### 1. 敏感数据

trace 里有用户输入、模型输出、工具返回——含个人信息、业务数据、可能的凭据。措施：**分级**（元数据 vs 内容）、**脱敏**（PII 识别与替换，在采集侧做）、**访问控制**（内容只对有权限的角色可见）、**保留期**（内容短、元数据长）、**不记凭据**（工具参数里的 token 在打点前抹掉）、**用户删除请求**能定位并删除。OTel 约定里内容默认可关，就是为此。

### 2. 采样

全量存元数据（usage、时长、状态、版本——面板与告警需要），**内容按比例采样**（1–10%），**bad case 全量**（负反馈、错误、卫士触发、越权、拒答的 trace 内容必存——它们才是你要看的）。尾采样（先看结果再决定存不存内容）比头采样合理，但要在 Collector 里缓冲。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：分级采样——元数据（usage · 时长 · 状态 · 版本）全量长保留，面板与告警要它；内容（完整输入输出、工具返回）按 1–10% 比例采样、脱敏、短保留、进对象存储；bad case（负反馈 · 错误 · 卫士触发 · 越权 · 拒答）的内容全量必存；尾采样在 Collector 里缓冲到会话结束再决定
flowchart TB
    T["一条完成的 trace"] --> M["<b>元数据</b><br/>• usage、时长、状态、版本六元组、错误类型<br/>• → 全量 · 列式库 · 长保留（面板与告警）"]
    T --> D{"尾采样：是 bad case 吗？<br/>负反馈 · 错误 · 卫士触发 · 越权 · 拒答"}
    D -->|"是"| BC["<b>内容全量必存</b><br/>→ 脱敏 → 对象存储 + 引用 → bad case 队列"]
    D -->|"否"| P{"按比例 1–10%"}
    P -->|"抽中"| C["<b>内容采样存</b><br/>→ 脱敏 → 对象存储 · 短保留"]
    P -->|"未抽中"| N["内容丢弃，只留元数据"]
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    classDef dec fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef ok fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    classDef g fill:#f0f0f0,stroke:#888,color:#222
    class T,M n
    class D,P dec
    class BC bad
    class C ok
    class N g
```

### 3. 成本

一条模型调用 span 含完整输入几十 KB；一个 50 步 agent 会话几 MB；每天十万会话就是几百 GB / 天。内容走对象存储 + 引用、元数据进列式库、按保留期分层——比"全部进 trace 后端"便宜一个量级。工具按 trace 量计费时先算账。

## 六、从 trace 到指标、面板与告警

trace 记下来之后，大部分时候没人逐条去看：面板看的是从 span 聚合出来的指标，告警盯的也是它们。引言里说的「供应商静默升级要从 trace 的指标里看出来」，《回归与门禁》的在线信号，《可追溯》的失败分类分布，都是这一章的产物。例子沿用第二章的 `refund-bot`。

### 1. 从 span 派生哪些指标

每个指标都从某种 span 的某几个属性算出来，而且几乎都只用元数据——第五章说过元数据是全量保存的，所以这些指标是全量算的。

| 指标 | 从哪种 span、哪几个属性 | 怎么算 | 看什么 |
|---|---|---|---|
| 每任务成本 | 模型调用 span 的 usage 五项，挂到 turn span 上汇总 | usage × 带日期的价目，按 turn 求和，看 p50 / p95 | 弯路变多、上下文变长 |
| 缓存命中率 | 模型调用 span 的缓存读 token、输入 token | 缓存读 ÷（缓存读 + 未缓存输入） | 前缀被改坏 |
| TTFT、总时长 p50 / p95 | 模型调用 span 的 TTFT 与时长；OTel 的 `gen_ai.client.operation.duration` | 按桶取分位数 | 供应商变慢、思考变多 |
| 截断率 | 模型调用 span 的 `gen_ai.response.finish_reasons` | 结束原因为长度上限的比例 | `max_tokens` 不够、模型变啰嗦 |
| 格式失败率 | 解析失败的事件（挂在 turn 上） | 失败次数 ÷ 需要结构化输出的调用数 | prompt 或模型改了输出形状 |
| 工具错误率 | 工具调用 span 的 `error.type` | 按工具名分组的错误比例 | 下游服务坏了 |
| 拒答率 | turn span 的状态 | 状态为拒答的比例 | 安全策略或模型变严 / 变松 |
| 卫士触发率 | turn 上的卫士事件 | 按卫士类型计数 ÷ 任务数 | 死循环、预算耗尽变多 |

Table: 从 span 派生的指标

OTel GenAI 约定里已经有两个现成的客户端指标：`gen_ai.client.token.usage`（按 `gen_ai.token.type` 分输入、输出）和 `gen_ai.client.operation.duration`；其余的要自己从 span 聚合。

### 2. 按版本标签切

同一个指标，不切的时候是一条线，切开之后才知道是谁变了。切分的维度就是第二章会话级记的版本六元组，加上模型调用 span 上供应商回报的 `gen_ai.response.model`：

- **`gen_ai.response.model`**：请求里写的是别名时，供应商实际用的快照只在响应里；静默升级在这个维度上表现为一个新值出现；
- **`app.prompt_version`、`app.toolset`**：自己发布的版本，灰度时新旧两条线并排；
- **租户、功能**：成本与配额（《生产化与运营》）。

![span 元数据聚合成按快照切的时间序列](/img/in-post/tracing-spans-opentelemetry-genai-conventions-and-tooling-spans-to-series.svg)

`refund-bot` 两个小时的模型调用 span，每分钟约 170 条；13:00 供应商把别名背后的快照从 `snap-0901` 换成了 `snap-1015`，请求一个字没改。下面的代码生成这两小时的 span 元数据（示意数据，固定随机种子），按快照切出截断率和 TTFT p95，再演示只拿存了内容的 trace 去数会错多少：

```python title="从 span 元数据算按快照切的指标，以及采样 trace 为什么不能直接数"
import random
from statistics import quantiles

rng = random.Random(7)
RATE = 0.05                                   # 正常 trace 的内容采样率

# 两小时、每分钟约 170 个轮次的模型调用 span（只看元数据，全量都有）
spans = []
for minute in range(120):
    model = "snap-0901" if minute < 60 else "snap-1015"       # 13:00 供应商换了快照
    for _ in range(170):
        long = model == "snap-1015" and rng.random() < 0.6
        ttft = rng.lognormvariate(6.4 if not long else 6.8, 0.35)   # 毫秒
        trunc = rng.random() < (0.008 if model == "snap-0901" else 0.031)
        bad = trunc or rng.random() < 0.015                           # 截断、错误、差评
        spans.append({"minute": minute, "gen_ai.response.model": model, "ttft_ms": ttft,
                      "finish_reason": "length" if trunc else "stop", "bad": bad,
                      # !ref keep
                      "content_kept": bad or rng.random() < RATE})

def p95(xs):
    return quantiles(xs, n=20)[-1]

# ① 全量元数据：按快照切
for m in ("snap-0901", "snap-1015"):
    rows = [s for s in spans if s["gen_ai.response.model"] == m]
    trunc = sum(s["finish_reason"] == "length" for s in rows) / len(rows)
    print(f"{m}: {len(rows)} 次调用，截断率 {trunc:.1%}，TTFT p95 {p95([s['ttft_ms'] for s in rows]):.0f} ms")

# ② 只用存了内容的 trace 直接数
kept = [s for s in spans if s["content_kept"]]
naive = sum(s["finish_reason"] == "length" for s in kept) / len(kept)
# !ref weight
w = [1 if s["bad"] else 1 / RATE for s in kept]
weighted = sum(wi for wi, s in zip(w, kept) if s["finish_reason"] == "length") / sum(w)
full = sum(s["finish_reason"] == "length" for s in spans) / len(spans)
print(f"存了内容的 trace {len(kept)} 条，直接数截断率 {naive:.1%}；加权 {weighted:.1%}；全量元数据 {full:.1%}")
```

在 macOS 12、Python 3.9 上运行的输出：

```text
snap-0901: 10200 次调用，截断率 0.9%，TTFT p95 1086 ms
snap-1015: 10200 次调用，截断率 3.4%，TTFT p95 1482 ms
存了内容的 trace 1674 条，直接数截断率 26.2%；加权 2.3%；全量元数据 2.1%
```

**说明**：

- 按快照切开，截断率从 0.9% 到 3.4%、TTFT p95 从 1,086 ms 到 1,482 ms，换快照的时间点和指标跳变的时间点对得上；不切的话，两小时的截断率是 2.1%，只是「有点高」。
- 这两个数都从元数据算：20,400 条 span 每条都有 `finish_reason` 和 TTFT，不依赖内容有没有被存下来。

### 3. 采样 trace 不能直接做全量计数

第五章的采样策略是元数据全量、内容按 5% 抽、bad case 内容全存。[这条规则](#keep)让存了内容的 trace 天然偏向 bad case：例子里存了内容的 1,674 条，截断率直接数是 26.2%，是真实值 2.1% 的十几倍。

- **计数和比例从元数据算**：调用数、截断率、错误率、成本，都用全量的元数据；
- **只能从内容算的指标按权重回推**：比如 judge 在内容上打的「答非所问率」。每条存了内容的 trace 带上它被保存的概率，按倒数加权（[权重](#weight)：bad case 是 1，正常的是 1 ÷ 5% = 20）。例子里加权后是 2.3%，与全量的 2.1% 差在抽样误差；
- **两个前提**：采样决定要记在 trace 上（`app.sample_rate` 一类属性），否则事后算不出权重；从 span 生成指标的那一步要放在尾采样之前（例如 OTel Collector 的 spanmetrics connector 接在采样处理器前面），否则指标是在采样后的数据上算的。

### 4. 面板

面板按「出了事先看哪」排，一行一个问题，每张图都按版本标签切：

| 行 | 图 | 切分 |
|---|---|---|
| 质量 | 截断率、格式失败率、拒答率、在线 judge 分（加权） | `gen_ai.response.model`、`app.prompt_version` |
| 延迟 | TTFT 与总时长 p50 / p95 | `gen_ai.response.model`、模型提供方 |
| 成本 | 每任务成本 p50 / p95、缓存命中率 | 功能、租户、`app.prompt_version` |
| agent | 卫士触发率、工具错误率、失败分类分布（《可追溯》） | 工具名、任务类型 |
| 版本 | 每个快照 / prompt 版本的流量占比 | — |

Table: 一个应用的面板布局

最后一行「版本」是给前面几行对时间线用的：任何一条线跳了，先看这一行在同一时刻有没有出现新值。

### 5. 告警

告警分两种，规则不同：

1. **阈值告警**：指标越过一条固定的线，例如截断率 15 分钟内高于 2%、TTFT p95 高于 SLO、工具错误率高于 5%。线按评测集上的基线与业务容忍度定。
2. **变化告警**：指标与自己的历史比，例如截断率比前 7 天同时段高 3 倍、每任务成本 p95 比昨天高 50%；以及维度上出现新值——`gen_ai.response.model` 出现一个没见过的快照，本身就是一条告警，不用等指标变坏。

例子里 13:00 会先后触发两条：`gen_ai.response.model` 出现新值 `snap-1015`（立刻），截断率超过 2%（第一个 15 分钟窗口结束时）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：从 span 到告警：元数据在尾采样之前聚合成按版本切的时间序列，面板画它、告警盯它；告警触发后用同一组标签去捞 trace，内容只在存了的那部分里看，bad case 进队列
flowchart TB
    SP["<b>span 元数据（全量）</b><br/>• usage、TTFT、finish_reason、error.type<br/>• gen_ai.response.model、app.prompt_version"]
    SP --> MET["<b>派生指标（尾采样之前）</b><br/>• 按 10 分钟桶 × 版本标签分组<br/>• 计数、比例、分位数"]
    SP --> SAMP["<b>尾采样</b><br/>• bad case 内容全存<br/>• 其余按 5%，记下采样率"]
    MET --> PANEL["<b>面板</b><br/>质量、延迟、成本、agent、版本五行"]
    MET --> AL{"告警"}
    AL -->|"阈值：截断率 > 2%"| Q["<b>按同一组标签捞 trace</b><br/>• snap-1015、13:00 之后<br/>• 打开存了内容的那些"]
    AL -->|"变化：出现新快照"| Q
    SAMP --> Q
    Q --> BQ["<b>bad case 队列</b><br/>《可追溯》：定位、修、变成用例"]
    classDef n fill:#fff7e0,stroke:#c98a00,color:#222
    classDef d fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef o fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef r fill:#fdecea,stroke:#c0392b,color:#222
    class SP,SAMP n
    class MET,PANEL d
    class AL,Q r
    class BQ o
```

告警要连到 trace：告警消息里带上切分标签和时间窗，点开就是这一组 span 的列表；其中存了内容的直接打开，bad case 进[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)的队列。确认是供应商换了快照之后，下一步是[《回归与门禁》](/regression-gates-silent-model-updates-ab-and-online-evaluation.html)：在评测集上对新快照重跑，决定钉回旧快照还是接受新行为。

### 6. 小结

- 面板与告警的指标几乎都从 span 元数据派生：成本、缓存命中率、TTFT 与时长、截断率、格式失败率、工具错误率、拒答率、卫士触发率。
- 每个指标按版本标签切：`gen_ai.response.model` 上出现新值就是静默升级，`app.prompt_version` 让灰度两条线并排。
- 存了内容的 trace 偏向 bad case，直接数会把比例放大十几倍；计数用全量元数据，只能从内容算的指标按采样率的倒数加权，采样率要记在 trace 上，指标在尾采样之前生成。
- 告警分阈值与变化两种，维度出现新值本身是告警；告警带标签和时间窗，连回 trace 与 bad case 队列。

## 七、本文小结

- 三级树：会话（版本六元组、权限档、总成本）→ 任务（输入输出、状态、反馈）→ span（模型调用：完整输入输出、五项 usage、effort、stop_reason、TTFT；工具：参数结果沙箱审批幂等 id；检索：查询候选排序块 id）+ 事件（压缩、卸载、卫士、审批、决策点）+ 子会话链接。
- OTel GenAI 约定：
  - 内容：`{operation} {model}` 命名、`gen_ai.provider.name`、请求 / 响应 / 用量 / agent / 工具属性、内容事件、指标；
  - 2026 年的现状：迁入独立仓库、全部 Development 无 Stable、属性改名（`system` → `provider.name`）、`invoke_agent` 拆分、span 扩展到 agent 循环、OpenInference 映射、Langfuse SDK v3 基于 OTel；
  - 用法：按约定打点、钉版本、改名当破坏性变更、后端归一、业务属性用 `app.*`。
- 工具：Langfuse、LangSmith、Phoenix、Braintrust、Helicone、APM 模块，按评测闭环 / 自托管 / 成本 / 栈选；自建最小集；trace 是会话日志的可观测投影。
- 敏感数据分级脱敏访问控制短保留不记凭据；元数据全量、内容按比例、bad case 全量；内容进对象存储。
- 指标从全量元数据派生（成本、命中率、TTFT、截断率、格式失败、工具错误、拒答、卫士），按 `gen_ai.response.model` 与 `app.*` 版本切；存了内容的 trace 偏向 bad case，例子里直接数截断率 26.2%、真实 2.1%，只能从内容算的指标按采样率倒数加权；告警分阈值与变化两种，新快照出现即告警，连回 bad case 队列。

**落地顺序**：

1. 按三级树打点：模型 span 记完整输入输出（或可重建的引用）、五项 usage、effort、stop_reason、TTFT，工具 span 记沙箱与审批，会话记版本六元组（[第二章](#二每种-span-记什么)）。
2. 用 `gen_ai.*` 命名、`app.*` 放业务属性，钉 `OTEL_SEMCONV_STABILITY_OPT_IN`，框架升级时 diff 属性名，后端做归一映射（[第三章](#三opentelemetry-genai-语义约定)）。
3. 选工具看评测闭环与自托管，从开源起步；trace 与会话日志一份数据两种视图（[第四章](#四工具与自建)）。
4. 内容脱敏、分级、短保留，元数据全量长保留，bad case 内容全量（[第五章](#五敏感数据采样保留与成本)）。
5. 算 trace 的账：内容进对象存储、元数据进列式库（[第五章](#五敏感数据采样保留与成本)）。
6. 在尾采样之前从 span 派生指标，面板按版本标签切，给 `gen_ai.response.model` 出现新值配告警（[第六章](#六从-trace-到指标面板与告警)）。

## 八、自测

1. 一条模型调用 span 只记了输入输出的前 500 字符与总 token 数。[《可追溯》](/traceability-record-replay-decision-logs-failure-taxonomy-and-feedback.html)里讲的哪些事做不了？

   <details markdown="1"><summary>答案</summary>
   录制回放（要完整输出含思考块）、bad case 复现（要完整输入）、缓存与成本分析（要缓存读写与推理 token 分项）、非确定性定位（要完整请求体）。记完整内容或可重建的引用（prompt 版本 + 历史事件 id）。详见[第二章](#二每种-span-记什么)。
   </details>

2. 团队把 prompt 版本存在 `gen_ai.prompt.version` 属性里。有什么问题？

   <details markdown="1"><summary>答案</summary>
   `gen_ai.*` 是 OTel 约定的命名空间且仍在 Development，自造的 `gen_ai.*` 属性会与将来的约定冲突、被后端误解或在归一映射时被改写。业务属性用自己的命名空间（`app.prompt.version`）。详见[第三章](#三opentelemetry-genai-语义约定)。
   </details>

3. 升级了一个 agent 框架后，面板上"按提供方的成本"图全空了。最可能原因？怎么防？

   <details markdown="1"><summary>答案</summary>
   框架开始发新版约定的属性（如 `gen_ai.system` → `gen_ai.provider.name`），面板查询还用旧名。防：钉 `OTEL_SEMCONV_STABILITY_OPT_IN`，升级时 diff 属性名，把改名当破坏性变更走发布流程，在 Collector 做旧名到新名的归一映射让面板对两代都有效。详见[第三章](#三opentelemetry-genai-语义约定)。
   </details>

4. 每天 20 万会话、平均每会话 2 MB trace 内容。全存要多少？怎么降到可承受？

   <details markdown="1"><summary>答案</summary>
   约 400 GB / 天、一年 146 TB——不可承受。降：元数据（几 KB / 会话）全量长保留进列式库；内容按 5% 采样加 bad case（负反馈、错误、卫士、越权）全量，进对象存储只存引用；内容保留 30 天、元数据一年；大工具返回本来就卸载只存引用。量级降到每天几十 GB 且多数在便宜的对象存储。详见[第五章](#五敏感数据采样保留与成本)。
   </details>

5. 为什么说 trace 是会话日志的"可观测投影"？维护两套会怎样？

   <details markdown="1"><summary>答案</summary>
   《工具、Agent 与 harness》的[《agent 运行时》](/agent-runtime-sessions-persistence-and-durable-execution.html)的事件溯源日志已含每步的输入输出、工具、审批、压缩——它是运行时的状态与事实来源；trace 需要的就是这些内容按 OTel 形状组织，可以从日志导出 span。两套会不一致（日志里有的 trace 里没有、时间戳与 id 对不上）、双倍存储、bad case 在两处找。一份数据两种视图。详见[第四章](#四工具与自建)。
   </details>

6. 团队用「最近 24 小时存了内容的 trace」算拒答率，得到 18%，而用户投诉不多。内容采样策略是正常 trace 抽 5%、bad case（含拒答）全存。这个 18% 能信吗？该怎么算？

   <details markdown="1"><summary>答案</summary>
   不能。拒答属于 bad case，内容全存；正常 trace 只存了 5%，分母被缩小了约 20 倍，比例被放大。拒答率是计数，应从全量元数据算（turn span 的状态）；只能从内容算的指标，按保存概率的倒数加权（bad case 权重 1、正常 20），前提是采样率记在 trace 上、指标在尾采样之前生成。详见[第六章](#六从-trace-到指标面板与告警)。
   </details>

[^q0]: 三级树：会话 span 记用户 / 租户、版本六元组（prompt、模型快照、工具集、检索配置、harness、权限档）、时间、总成本；任务 / 轮次 span 记用户输入、最终输出、状态（完成 / 部分 / 失败 / 拒答）、成本、时长、用户反馈；模型调用 span 记完整输入（或 prompt 版本 + 历史事件 id 的可重建引用）、完整输出含思考块、usage 五项（输入 / 输出 / 缓存读 / 缓存写 / 推理）、模型 id 与快照、effort、temperature、stop_reason、TTFT 与总时长、错误与重试、供应商请求 id；工具 span 记名称、参数、结果或卸载引用、耗时、沙箱与拒绝、审批请求与决定、幂等 id、错误；检索 span 记改写前后查询、过滤含权限、两路候选与分数、RRF 与 rerank 后排序、进上下文的块 id、零结果；事件挂在 turn 上——压缩、卸载、卫士、审批、决策点；子会话 id 双向链接成森林。详见[第一章](#一总览)、[第二章](#二每种-span-记什么)。

[^q1]: 内容：span 名 `{operation} {model}`、操作（chat / embeddings / execute_tool / invoke_agent / create_agent / 检索 / 记忆）、`gen_ai.provider.name` 作风味判别、请求响应用量属性（2026 年加缓存与推理 token）、agent 属性（id / name / version）、工具属性、内容事件（默认可关）、时长 / 用量 / TTFT / 流式指标。现状（2026-09）：约定迁入独立仓库 `semantic-conventions-genai`（核心 v1.42.0 于 2026-06 移走全部 GenAI 内容）；所有 GenAI 专属元素仍 Development、无一 Stable；属性改名 `gen_ai.system` → `gen_ai.provider.name`，`invoke_agent` 拆 client / internal，`execute_tool` 命名收紧；`OTEL_SEMCONV_STABILITY_OPT_IN` 切换新旧约定；span 扩展到整个 agent 循环；OpenInference 映射、Langfuse Python SDK v3 基于 OTel 构建。用法：按约定打点、钉版本、改名当破坏性变更、框架混发几代时在后端归一、业务属性放 `app.*` 不塞 `gen_ai.*`。详见[第三章](#三opentelemetry-genai-语义约定)。

[^q2]: 工具：Langfuse（开源自托管、OTel、trace + prompt 管理 + 评测）、LangSmith（LangChain 栈）、Arize Phoenix（开源、OpenInference）、Braintrust（trace 到评测闭环）、Helicone（网关式）、APM 的 LLM 模块；按评测闭环、自托管、成本（按 trace 量计费）、栈选，多从开源起步。自建最小集：OTel SDK → Collector → ClickHouse / 对象存储 → Grafana，加完整内容存储、采样查询、bad case 队列；理由是合规与规模成本。trace 是会话日志的可观测投影，一份数据两种视图。敏感数据：元数据与内容分级、采集侧脱敏 PII、内容访问控制、内容短保留元数据长保留、工具参数里的凭据打点前抹掉、支持用户删除。采样：元数据全量、内容 1–10%、bad case（负反馈、错误、卫士、越权、拒答）内容全量，尾采样优于头采样。成本：每会话几 MB 内容、十万会话几百 GB / 天——内容进对象存储存引用、元数据进列式库、按保留期分层。详见[第四章](#四工具与自建)、[第五章](#五敏感数据采样保留与成本)。

[^q3]: 面板与告警的指标几乎都从 span 元数据派生，而元数据是全量的：每任务成本（usage 五项 × 价目，按 turn 求和）、缓存命中率、TTFT 与总时长 p50 / p95（OTel 有 `gen_ai.client.operation.duration`、`gen_ai.client.token.usage`）、截断率（`finish_reasons`）、格式失败率、工具错误率（`error.type`）、拒答率、卫士触发率；每个都按 `gen_ai.response.model`、`app.prompt_version` 等版本标签切，静默升级表现为响应快照出现新值、指标在同一时刻跳变（例子里截断率 0.9% → 3.4%、TTFT p95 1,086 → 1,482 ms）。采样过的 trace 不能直接计数：bad case 内容全存、其余 5%，存了内容的那部分偏向 bad case，例子里直接数截断率 26.2%、真实 2.1%；计数用元数据，只能从内容算的指标按保存概率倒数加权（加权后 2.3%），采样率要记在 trace 上、指标要在尾采样之前生成。告警分阈值与变化两种，维度出现新值本身是告警，告警带标签与时间窗连回 trace 和 bad case 队列。详见[第六章](#六从-trace-到指标面板与告警)。
