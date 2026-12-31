---
layout: post
series: agent-and-harness
title: "工具、Agent 与 harness（03）：agent 运行时——会话、持久化与 durable execution"
subtitle: "The Agent Runtime: Sessions, Persistence and Durable Execution"
tags: [AI, LLM, AI-Application, Agent, Harness, Durable Execution]
catalog: true
date: 2026-11-10
---

后端工程师熟悉两种服务：传统应用服务（毫秒级、确定性、无状态或状态在数据库）与模型 serving（秒级、一个请求进一串 token 出、状态是请求内的 KV cache）。agent 运行时是第三种：一次"调用"分钟到小时、几十次模型调用与工具执行交替、控制流由模型决定、可能挂起几小时等人批准、每一步都要能在崩溃后续上。直接用 Web 框架写 agent 的团队会在两件事上撞墙——"用户关了页面、任务还在跑"与"服务重启、任务从头开始"。这一篇讲第三种服务形态的核心数据结构与三种交付方式。

核心数据结构是**事件溯源的会话日志**：把模型看到的一切、做的一切按顺序追加到一个不可变的日志里，状态从日志派生。DeepSeek Harness 把它写成不变量"模型可见 ⟺ 已记录"，resume、fork、replay 在同一个事件流上操作；Codex 的 `rollout` 与 `thread-store` 是同一思想的 Rust 实现；LangGraph 的 checkpoint 与 Temporal 一类 durable execution 引擎是它在工作流领域的老前辈。交付方式有三种：托管运行时（OpenAI Agents API，2026-09-10 公测）、库（Agents SDK / Agent SDK）、自托管 harness（DeepSeek Harness）——[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)比较，这一篇讲它们共同要解决的问题。

本篇要回答的核心问题是：

> **为什么 agent 运行时是一种新的服务形态，它与传统服务、模型 serving 差在哪？[^q0] 事件溯源的会话日志解决什么，"模型可见 ⟺ 已记录"意味着什么？[^q1] durable execution 是什么，托管运行时与自托管各换了什么？[^q2]**

## 一、总览

本篇按**运行时要提供的几件事、再到谁来提供**来组织。第一章的对照表说明 agent 运行时为什么是第三种服务形态；第二至四章是运行时自己要做的：第二章是核心数据结构——事件溯源的会话日志，第三章在日志上做崩溃后续跑（durable execution），最后一节用一段能跑的代码演示事件日志加幂等键怎样挺过「执行之后、记结果之前」的崩溃；第四章在日志上做挂起、唤醒、事件流、中断与会话隔离；第五章看这些能力的三种交付形态各把哪些层交给谁。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：会话日志是核心数据结构，崩溃续跑和挂起唤醒都建在它上面，再看三种交付形态由谁提供这些能力
flowchart TB
    subgraph RT["运行时自己要做的（第二至四章）"]
        direction TB
        C2["<b>事件溯源的会话日志（第二章）</b><br/>• 只追加，状态从日志派生<br/>• 模型可见 ⟺ 已记录<br/>• DeepSeek Harness 的日志、Codex 的 rollout"]
        C3["<b>durable execution（第三章）</b><br/>• 每步持久化，崩溃后从断点续跑<br/>• LangGraph checkpoint、Temporal、自己实现的最小集<br/>• 事件日志 + 幂等键：不漏做、不重做"]
        C4["<b>挂起、唤醒、事件流与会话隔离（第四章）</b><br/>• 等人时释放 worker<br/>• 事件流从日志推前端<br/>• 中断与取消、会话隔离"]
        C2 -->|"日志落了盘，崩溃后从哪一步继续"| C3
        C3 -->|"等人、等事件时不占进程"| C4
    end
    C5["<b>三种交付形态（第五章）</b><br/>• 托管运行时：OpenAI Agents API<br/>• 库：Agents SDK、Claude Agent SDK、LangGraph<br/>• 自托管 harness：DeepSeek Harness"]
    C4 -->|"这些能力由谁提供"| C5
    classDef rt fill:#e3f2fd,stroke:#1565c0;
    classDef deliver fill:#e8f5e9,stroke:#2e7d32;
    class C2,C3,C4 rt;
    class C5 deliver;
```

**说明**：

- **事件溯源的会话日志**：把模型看到和做的一切按顺序追加成不可变事件，持久化、任意步重放、分叉三个问题一起解决（[第二章](#二事件溯源的会话日志)）。
- **durable execution**：工作流引擎的老概念，每步的输入、输出、决定落盘，崩溃后从最后一个持久化点继续；agent 借用时重放记录的模型输出，不重跑模型；日志保证不漏做，幂等键保证不重做（[第三章](#三durable-execution)）。
- **挂起、唤醒、事件流与会话隔离**：审批和外部事件让会话挂起、释放 worker；前端只是日志事件流的订阅者；中断在步骤边界进入，每个会话有自己的沙箱、凭据和预算（[第四章](#四挂起唤醒事件流与会话隔离)）。
- **三种交付形态**：托管运行时把 harness 交给供应商、绑定它的模型；库把原语交给你、运行时自己搭；自托管 harness 全部可换、自己运维（[第五章](#五三种交付形态)）。

### 1. 三种服务形态

| | 传统应用服务 | 模型 serving（《大模型推理系统揭秘》） | agent 运行时 |
|---|---|---|---|
| 一次调用 | 毫秒级，确定性 | 秒级；一个请求进、一串 token 出 | 分钟到小时；几十次模型调用 + 工具执行交替 |
| 状态 | 无状态，或存数据库 | 请求内的 KV cache，引擎自己管 | **每一步都要持久化**：崩溃、重启、等人之后从断点续跑 |
| 控制流 | 代码决定 | 无 | **模型决定**分支；运行时只提供边界（权限、预算、步数） |
| 等待 | 不等人 | 不等人 | 可能挂起几小时等人批准 |
| 副作用 | 代码可控 | 无 | 执行任意工具；需要沙箱与最小权限 |
| 并发单位 | 请求 | 请求 / batch | **会话**；会话内串行，会话间并行 |
| 失败 | 异常、超时 | 超时、OOM | 幻觉、死循环、预算耗尽、工具半成功——大多不是异常 |
| 资源瓶颈 | CPU / DB | GPU 显存与算力 | 模型 API 配额与费用、沙箱资源、等待中的会话数 |
| 最接近的老概念 | Web 框架 | 数据库引擎 | **工作流引擎 / durable execution** + actor + 沙箱 |

Table: 三种服务形态的对照

### 2. 运行时要提供的六件事

持久化与恢复、挂起与唤醒（等人、等外部事件）、事件流（每一步推给前端）、预算与超时、沙箱管理、会话隔离。本篇讲前三件与第六件；预算在[《最小 agent 循环的解剖》](/anatomy-of-the-agent-loop.html)讲过，沙箱在[《权限、沙箱与安全边界》](/permissions-sandboxes-and-security-boundaries-for-agents.html)。

### 3. 本文的章节安排

| 章 | 内容 |
|---|---|
| [二、事件溯源的会话日志](#二事件溯源的会话日志) | 为什么是日志、DeepSeek Harness：日志是状态、Codex：rollout 与 thread-store、日志里要有什么、日志的成本 |
| [三、durable execution](#三durable-execution) | 概念、LangGraph 的 checkpoint、Temporal、自己实现的最小集、事件日志与幂等键的崩溃演示 |
| [四、挂起、唤醒、事件流与会话隔离](#四挂起唤醒事件流与会话隔离) | 挂起等人、等外部事件、事件流推前端、中断与取消、会话隔离 |
| [五、三种交付形态](#五三种交付形态) | 三种交付形态各换了什么 |
| [六、本文小结](#六本文小结) | 要点回顾、落地顺序 |
| [七、自测](#七自测) | 5 道题 |

Table: 本文的章节安排

## 二、事件溯源的会话日志

### 1. 为什么是日志

agent 的状态是什么？用户说过的话、模型的每次输出（含思考块）、每次工具调用与结果、每次审批、每次压缩、每次子 agent 的调度、每次注入上下文的内容。把它们存成一个"当前状态"对象有三个问题：

1. 崩溃时对象在内存里；
2. 无法回答"第 17 步模型看到了什么"（《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)的非确定性调试要求）；
3. 无法从中间分叉。

**事件溯源**——只追加不可变的事件、状态从事件派生——三个问题都解决：

1. 日志落盘就是持久化；
2. 任意一步的上下文可以重放到那一步得到；
3. 从任意一步分叉就是复制前缀。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：会话日志的事件溯源：只追加不可改，重放到第 3 步得到当时的上下文，复制前缀再追加就是分叉，当前上下文是派生出来的
flowchart TB
    subgraph LOG["会话日志（只追加、不可改）"]
        direction TB
        E1["1 用户消息"] --> E2["2 模型输出（含 tool_call）"] --> E3["3 工具结果"] --> E4["4 审批：通过"] --> E5["5 模型输出"] --> E6["6 压缩摘要"] --> E7["7 …"]
    end
    E3 -. "重放 1–3" .-> D["<b>第 3 步时模型看到的上下文</b><br/>（调试：它当时为什么这么做）"]
    E4 -. "复制 1–4 再追加" .-> F["<b>从第 4 步分叉的新会话</b><br/>（换一个审批结果试试）"]
    E7 -. "重放 1–7" .-> C["<b>当前上下文</b><br/>（派生出来的，不单独存）"]
```

三条虚线就是三个问题的答案：

1. 崩溃后从日志尾部重放就是恢复；
2. 调试时重放到第 3 步就能看到模型当时的输入；
3. 分叉就是复制一段前缀。

状态永远不是"存"出来的，是"算"出来的。

### 2. DeepSeek Harness：日志是状态

DeepSeek Harness 把这做成了架构的中心。`packages/core/session` 拥有 append-only 的 `SessionEvent` 日志——"唯一事实来源"；`agent-loop` 每一步从日志**派生**历史（[《最小 agent 循环的解剖》](/anatomy-of-the-agent-loop.html)）。仓库规范里的不变量：

> **模型可见 ⟺ 已记录**：任何进入模型请求的东西都必须能从会话日志重建；一个新的模型可见输入需要一个会话事件。

含义：不存在"偷偷塞进上下文"的东西——系统提示、思考、工具调用与结果、子 agent 调度、每一次上下文注入（压缩摘要、卸载的定位符、记忆）都是事件。产品侧的 Trajectory 视图按来源检视每条记录；**resume、fork、search、replay 在同一个事件流上操作**——不需要为每个功能设计单独的存储。`session` 包组还有：JSONL 存储（默认）、检查点（保护请求、工具副作用、已完成的步骤）、投影包（从日志派生客户端要的值）、标题包、遥测包。会话格式有版本（`SESSION_FORMAT_VERSION`），事件类型默认"读时必须认识"——不认识的类型拒绝加载，除非事件标了 `ignorable: true`——这是日志作为长期资产的纪律：格式变了要迁移，不能静默丢事件。

### 3. Codex：rollout 与 thread-store

Codex 的会话对象持有历史，`rollout` crate 负责把每一步写成 rollout 记录（持久化），`thread-store` 管理线程（会话）的存储与查找，`message-history` 与 `history` crate 处理历史的呈现；"从已有 rollout 恢复会话"是仓库规范里列出的外部兼容面之一（"resuming sessions from existing rollouts"），与 app-server API、CLI 参数并列——说明日志格式被当作契约。远程压缩（`compact_remote_v2`）在日志里也是一条记录（《Prompt 与上下文工程》的[《上下文预算与压缩》](/context-budgeting-offloading-and-compaction.html)：加密 blob 作为 `compaction` item）。

### 4. 日志里要有什么

| 事件类 | 内容 | 为什么要记 |
|---|---|---|
| 用户输入 | 原文、附件引用、时间 | 起点 |
| 模型输出 | 文本、工具调用（`call_id`、参数）、思考块（原样，《模型作为组件》的[《推理模型的 API》](/reasoning-models-as-components-thinking-effort-and-state.html)）、`stop_reason`、usage | 重放、成本、推理状态 |
| 工具执行 | 调用、结果（含错误）、耗时、沙箱、是否卸载与定位符 | 配对、调试、审计 |
| 审批 | 请求、决定、决定者、时间 | 审计（谁批的）；挂起 / 唤醒的边界 |
| 上下文操作 | 压缩（摘要内容或 blob 引用）、清理了哪些、注入了什么（记忆、规则） | "模型可见 ⟺ 已记录" |
| 子 agent | 派发、参数、返回的摘要、子会话 id | 跨会话的追溯 |
| 系统 | 模型版本、prompt 版本、工具集版本、配置 | 《Prompt 与上下文工程》的[《prompt 当代码管》](/prompts-as-code-versioning-evals-and-context-vs-retrieval.html)的版本绑定；《评测、可观测与可追溯》的归因 |
| 卫士 | 哪个卫士触发、动作 | 健康度 |

Table: 会话日志里要记的事件

记完整的请求体（或能重建它的事件）是《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)定位非确定性、《评测、可观测与可追溯》的录制回放的前提。

### 5. 日志的成本

一个 50 步的任务日志几 MB（工具返回是大头——卸载后只剩定位符就小得多）；千万级会话的存储要分层（热的在数据库、冷的归档）；敏感数据（用户输入、工具返回里的业务数据）要脱敏、分级、设保留期（《评测、可观测与可追溯》的《trace》、《生产化与运营》的《治理与合规》）。

## 三、durable execution

### 1. 概念

durable execution 是工作流引擎领域的老概念：把一段长流程的每一步的**输入、输出、决定**持久化，进程崩溃后从最后一个持久化点继续，而不是从头；等待外部事件（人、定时器、回调）时不占进程。Temporal、Cadence、AWS Step Functions、Azure Durable Functions 是代表。agent 运行时的需求与它几乎一致——只是"步骤"由模型决定而不是代码，这让工作流引擎的"确定性重放"（重放时代码必须做同样的决定）要换成"重放事件而不重跑模型"（《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)：模型不可复现，所以重放的是记录的输出）。

### 2. LangGraph 的 checkpoint

LangGraph 把 agent 显式建成有状态的图：节点是步骤（调模型、调工具、条件分支），边由代码或模型的输出决定，每一步之后**checkpoint** 整个状态到存储；崩溃后从 checkpoint 恢复，人在环时图在某个节点挂起、审批后继续，`interrupt` 是一等原语。地图里把它作为"agent 运行时"这个概念的抓手——不是因为它是标准，是因为它把"每步持久化 + 挂起 + 恢复"做成了看得见的图。

### 3. 用 Temporal 一类引擎跑 agent

一条常见的架构：agent 循环写成 Temporal 工作流，每次模型调用与工具执行是一个 activity（有重试、超时、幂等 id），审批是一个 signal（工作流挂起等它，不占进程），定时器处理超时降级；Temporal 负责持久化、恢复、可见性。Gemini 的文档把 Temporal 列为官方集成框架之一。代价：模型调用的非确定性与工作流引擎的确定性重放假设要调和（activity 的结果被记录、重放时不重跑）；工作流历史的大小上限要与 agent 的日志大小对齐。

### 4. 自己实现的最小集

不用引擎时，最小实现是：

- 日志 append-only 落盘（每步 fsync 或写数据库）；
- 启动时从日志重建上下文并从最后一个未完成的步骤继续（未完成的工具调用要判断是否已执行——幂等 id，《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)）；
- 挂起点（等审批）把会话标为等待并释放 worker，唤醒时重新加载；
- 一个调度器分发会话到 worker，会话内串行、会话间并行。

这就是一个小型 durable execution 引擎。

```mermaid
%% 图：durable execution 的最小实现——每步的输入 / 输出 / 决定 append-only 落盘；进程在第 10 步崩溃后，新 worker 从日志重建上下文、检查第 10 步的工具调用是否已执行（幂等 id），从最后一个未完成的步骤继续而不是从头；等审批时会话标为等待、worker 归还，唤醒时重新加载
sequenceDiagram
    participant W1 as worker A
    participant LOG as 会话日志（append-only）
    participant W2 as worker B
    W1->>LOG: 步 8：模型输出 + tool_call(id=c8)
    W1->>LOG: 步 8：工具结果
    W1->>LOG: 步 9：模型输出 + tool_call(id=c9)
    Note over W1: ✗ 进程崩溃（c9 是否已执行？）
    W2->>LOG: 加载：重放 1–9 重建上下文
    W2->>W2: 查幂等表：c9 未执行 → 执行；已执行 → 取结果
    W2->>LOG: 步 9：工具结果
    W2->>LOG: 步 10：模型输出 + tool_call(rm -rf)：需要审批
    W2->>LOG: 会话状态 = 等待审批
    Note over W2: 释放 worker（不占着等几小时）
    Note over LOG: … 3 小时后用户批准 …
    W2->>LOG: 追加：审批通过（谁、何时）
    W2->>LOG: 步 10：工具结果 → 继续
```

### 5. 事件日志加幂等键：崩溃在执行之后、记结果之前

最小集里「崩溃后从日志继续」最容易出错的是这种情况：工具已经执行了，结果还没写进日志，进程就没了。下面用内存里的 SQLite 当日志、一个列表当「真正发出去的邮件」：

```python title="append-only 事件日志与幂等键：崩溃在「执行之后、记结果之前」"
import json
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
           " session TEXT, kind TEXT, call_id TEXT, data TEXT)")
sent = []                                         # 假装的外部世界：真正发出去的邮件


def append(session, kind, call_id, data):         # 只追加，不改不删
    db.execute("INSERT INTO events (session, kind, call_id, data) VALUES (?, ?, ?, ?)",
               (session, kind, call_id, json.dumps(data, ensure_ascii=False)))
    db.commit()


def send_email(call_id, to):                      # 工具自己用 call_id 去重：同一个 id 只发一次
    if call_id not in [c for c, _ in sent]:
        sent.append((call_id, to))
    return {"status": "sent", "to": to}


def execute(session, call_id, args, crash_before_result=False):
    done = db.execute("SELECT data FROM events WHERE session=? AND kind='result' AND call_id=?",
                      (session, call_id)).fetchone()
    if done:                                      # 日志里已有结果：直接取，不再执行
        return json.loads(done[0]), "取自日志"
    append(session, "intent", call_id, args)      # ① 先记下打算做什么
    result = send_email(call_id, **args)          # ② 执行，把 call_id 当幂等键传给工具
    if crash_before_result:
        raise SystemError("进程在写结果之前崩溃")
    append(session, "result", call_id, result)    # ③ 再记下结果
    return result, "新执行"


try:
    execute("s1", "c9", {"to": "a@example.com"}, crash_before_result=True)
except SystemError as e:
    print("第一次：", e)
print("恢复后重放：", execute("s1", "c9", {"to": "a@example.com"}))
print("再重放一次：", execute("s1", "c9", {"to": "a@example.com"}))
print("实际发出的邮件：", sent)
log = db.execute("SELECT kind, call_id FROM events ORDER BY seq").fetchall()
print("日志：", log)
```

```text title="运行输出（Python 3.12，只用标准库）"
第一次： 进程在写结果之前崩溃
恢复后重放： ({'status': 'sent', 'to': 'a@example.com'}, '新执行')
再重放一次： ({'status': 'sent', 'to': 'a@example.com'}, '取自日志')
实际发出的邮件： [('c9', 'a@example.com')]
日志： [('intent', 'c9'), ('intent', 'c9'), ('result', 'c9')]
```

恢复后日志里只有意图、没有结果，无法判断邮件到底发没发，所以只能再执行一次（日志里出现第二条 intent）；邮件没有重复发出，靠的是工具一侧用 `call_id` 去重。**日志保证不漏做，幂等键保证不重做，两样缺一不可。** 第三次重放直接从日志取结果。`rm`、`shell` 这类没法做成幂等的工具不能自动重放，恢复时要停下来问人。

放到真实运行时上做同一个崩溃测试：在第 10 步杀掉进程，重启后从日志恢复并继续，确认未完成的工具调用没有重复执行。

## 四、挂起、唤醒、事件流与会话隔离

### 1. 挂起等人

一个需要审批的工具调用：运行时把审批请求写进日志、把会话标为"等待审批"、释放 worker（不能让一个 worker 挂几小时等人点按钮）、把请求推给 UI；用户批准后，一个新的 worker 加载会话、追加审批事件、继续执行。挂起的会话是运行时的一个资源类别——"等待中的会话数"是它的容量指标（第一章的表）。超时策略：等了太久（几小时、一天）自动降级（取消、或以"未批准"继续）。

```mermaid
%% 图：一个会话的状态机——运行中 → 需要审批 / 等外部事件时挂起（写日志、释放 worker、推 UI）→ 批准 / 事件到达 / 定时器触发时唤醒（新 worker 加载日志继续）→ 完成或预算耗尽；用户中断在步骤边界进入；挂起等太久按超时策略降级
stateDiagram-v2
    direction LR
    state "Running（每步：追加事件）" as Running
    [*] --> Running: 领取任务
    Running --> Suspended: 需要审批 / 等 webhook /<br/>等定时器（写日志、<br/>释放 worker、推 UI）
    Suspended --> Running: 批准 / 事件到达 / 定时器<br/>（新 worker 从日志加载）
    Suspended --> Degraded: 等太久（几小时 / 一天）<br/>取消或按「未批准」继续
    Running --> Interrupted: 用户「停」（步骤边界）
    Interrupted --> Running: 新指令进日志
    Running --> Done: 最终回答
    Running --> Partial: 预算耗尽 / 卫士触发<br/>交付部分结果
    Done --> [*]
    Partial --> [*]
    Degraded --> [*]
```

### 2. 等外部事件

同一机制服务于等待长任务（一个 CI 跑 20 分钟）、等 webhook（付款回调）、等定时器（"明天再检查一次"——DeepSeek Harness 的 `schedule` 包）。MCP 2026-07-28 的 Tasks 扩展在协议层支持这种"提交后轮询、持久句柄"的长操作（[《工具调用与 MCP》](/tool-calling-mcp-tool-search-and-programmatic-tool-calling.html)）。

### 3. 事件流推前端

用户要看到 agent 在做什么：每一步的文本增量、工具调用、结果摘要、审批请求、进度。运行时把日志事件（或它的投影）流式推到客户端——Codex 的 app-server 是 JSON-RPC / WebSocket 服务，TUI、IDE 插件、Web 都是它的客户端，会话通过操作 / 事件通道与客户端通信（[《最小 agent 循环的解剖》](/anatomy-of-the-agent-loop.html)）；DeepSeek Harness 的 `web` / `sdk` / `acp` profile 是同一核心的不同面（[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)）。前端断开不影响任务（任务在运行时里，不在连接里）；重连后从日志补齐——这就是"用户关了页面任务还在跑"的正确形态。

> [!NOTE] 后端经验参照：断线补齐之于消费位点
> 前端记住自己读到的位置、重连后从那里续读，和 Kafka 消费者提交 offset、重启后从 offset 继续读是同一个机制：会话日志是那条日志，客户端是消费者，断开只影响消费者、不影响生产。对不上的地方：Kafka 的消费者是程序，只读不写；这里的客户端是人看的界面，还会把审批、中断这类事件写回同一个会话，通道是双向的，不只是一条订阅。

```mermaid
%% 图：任务在运行时里，不在连接里——Web 框架直接跑 agent 时任务随 HTTP 连接消失、重启从头；运行时形态下任务在 worker + 日志里，前端只是日志事件流的一个订阅者，断开不影响任务，重连后从日志补齐；Codex 的 app-server、DeepSeek Harness 的 web / sdk / acp profile 都是同一核心的不同面
flowchart LR
    subgraph RT["agent 运行时"]
        direction TB
        WK["worker：跑循环"] -->|"每步追加"| LOG["会话日志"]
        LOG -->|"投影 / 事件流"| SRV["<b>app-server</b><br/>JSON-RPC / WebSocket"]
    end
    SRV --> UI1["TUI"]
    SRV --> UI2["IDE 插件"]
    SRV --> UI3["Web"]
    UI3 -.->|"关页面：任务照跑"| X["✗ 连接断"]
    X -.->|"重连：从日志补齐"| SRV
    classDef rt fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef ui fill:#eef6ff,stroke:#5b8fd6,color:#222
    classDef bad fill:#fdecea,stroke:#c0392b,color:#222
    class WK,LOG,SRV rt
    class UI1,UI2,UI3 ui
    class X bad
```

### 4. 中断与取消

用户中途说"停"或"换个方向"：运行时要能在步骤边界中断（正在运行的工具要能取消——超时与进程管理）、把中断作为事件记录、让模型在下一步看到新的指令。Codex 的 `Op` 里有中断；LangGraph 的 `interrupt`；这些都要求循环在每一步之间检查中断信号，而不是一口气跑完。

### 5. 会话隔离

多用户、多租户下每个会话有自己的工作目录 / 沙箱、自己的凭据、自己的预算；日志按会话分区；子 agent 的会话与父会话关联但隔离。一个会话的失控（死循环、大量工具调用）不能影响其他会话——按会话的限流与预算（《模型作为组件》的[《客户端工程》](/llm-client-engineering-retries-timeouts-streaming-and-rate-limits.html)的令牌桶在这里按会话分）。

## 五、三种交付形态

### 1. 托管运行时：OpenAI Agents API

2026-09-10 公测。OpenAI 的说法："有用的 agent 需要强大的 harness 管上下文、高效用工具、协调子 agent，还需要能让它们可靠运行几天的基础设施——有文件、能跑代码、能存中间结果的环境"，Agents API 把"驱动 Codex 的同一 harness 与基础设施"以 API 交付。分工是：**OpenAI 托管并维护 harness**（会话状态、编排、上下文压缩、恢复、tool search、程序化工具调用、并行子 agent），**你选计算环境**（OpenAI 托管沙箱、自己的基础设施、或 Blaxel / Cloudflare / Daytona / DigitalOcean / E2B / Modal / Oracle / Runloop / Vercel 九家合作方——覆盖全托管、VPC、不同的 CPU / GPU / 内存配置）；连 MCP server、自定义函数、内置工具；无额外费用，只收模型、工具、容器用量。一位早期用户说"把 harness 与沙箱分开后，失败的 agent 响应减少了 86%"；另一些报告 4 倍延迟降低、60% 每案成本降低。

它换到：零运行时基础设施、供应商维护的 harness 迭代、上线一次 API 调用。它付出：**绑定 OpenAI 的模型**（harness 与模型是一体交付的）、会话日志在 OpenAI 侧（可观测与合规按它的能力）、harness 的行为不可替换（压缩策略、权限判定用它的）。

### 2. 库：Agents SDK / Claude Agent SDK / LangGraph

控制权在你的进程：循环、工具、持久化、权限回调由你的代码组织，SDK 提供原语（Claude Agent SDK 的 `canUseTool` 回调、hooks、子 agent 定义、`settingSources`；OpenAI Agents SDK 的 handoff；LangGraph 的图与 checkpoint）。换到：全部可控、可换模型（LangGraph）或深度集成一家（两家 SDK）、日志在你这里。付出：持久化、挂起、事件流、隔离都要自己搭——第三、四章的全部。

### 3. 自托管 harness：DeepSeek Harness 一类

一个完整的产品级 harness 的源码，在你的基础设施上跑：循环、会话日志、工具、沙箱、审批、压缩、子 agent、UI 全在，且每一个都是可替换的插件；多模型（官方适配器加 pi-ai 的模型目录）；五个 profile（web / headless / sdk / sdk-minimal / acp）对应四种面。换到：全部可控、可审计、多模型、不绑供应商。付出：自己运维、跟进它的"会有破坏兼容的变更"、需要有人读得懂它。

### 4. 怎么选

| 判据 | 托管（Agents API） | 库（SDK） | 自托管 harness |
|---|---|---|---|
| 模型 | OpenAI | 一家或多家（LangGraph） | 多家 |
| 运行时工程量 | 零 | 全部自己 | 运维 + 定制 |
| 日志与合规 | 供应商侧 | 你 | 你 |
| 定制深度 | 工具与沙箱 | 全部（自己写） | 全部（换插件） |
| 适合 | 快速上线、OpenAI 模型、接受托管 | 需要深度控制、已有运行时基础 | 多模型、合规要求、平台团队 |

Table: 托管、库与自托管 harness 的选择判据

拿不准时先用托管或库做原型，但日志格式自己定，将来换形态时会话能迁过去。

[《源码级对照》](/coding-agent-harness-comparison-codex-deepseek-harness-claude-code.html)把三种形态与四个 harness 的十二个维度放在一起。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
%% 图：三种交付形态各把哪些层交给谁——托管（Agents API）：OpenAI 维护 harness 与会话日志，你选沙箱、接工具，绑 OpenAI 模型；库（SDK）：SDK 给原语，循环 / 持久化 / 挂起 / 事件流由你搭，日志在你这里；自托管 harness：整个产品级 harness 的源码在你的基础设施上跑，每层都是可换的插件，多模型
flowchart LR
    subgraph H["托管：Agents API"]
        direction TB
        H1["模型：OpenAI（绑定）"] ~~~ H2["<b>harness：OpenAI 维护</b><br/>• 压缩<br/>• 权限<br/>• 子 agent<br/>• 恢复"] ~~~ H3["会话日志：OpenAI 侧"] ~~~ H4["沙箱：你选（托管 / 九家 / 自有）"] ~~~ H5["工具：你接"]
    end
    subgraph S["库：Agents SDK · Claude Agent SDK · LangGraph"]
        direction TB
        S1["模型：一家或多家"] ~~~ S2["harness：SDK 给原语，你组织循环"] ~~~ S3["会话日志：你搭"] ~~~ S4["挂起 · 事件流 · 隔离：你搭"] ~~~ S5["工具：你接"]
    end
    subgraph D["自托管 harness：DeepSeek Harness"]
        direction TB
        D1["模型：多家（适配器）"] ~~~ D2["harness：完整源码，每层是插件"] ~~~ D3["会话日志：你的基础设施"] ~~~ D4["运维 · 跟进破坏性变更：你"] ~~~ D5["工具：你接"]
    end
    H ~~~ S ~~~ D
    classDef v fill:#fff7e0,stroke:#c98a00,color:#222
    classDef y fill:#eefaf0,stroke:#4d9a5c,color:#222
    classDef lock fill:#fdecea,stroke:#c0392b,color:#222
    class H1 lock
    class H2,H3 v
    class H4,H5,S1,S2,S3,S4,S5,D1,D2,D3,D4,D5 y
```

## 六、本文小结

- agent 运行时是第三种服务形态：分钟到小时、模型决定控制流、每步持久化、可挂起等人、并发单位是会话、失败多不是异常、瓶颈在 API 配额与等待中的会话数；最接近的老概念是 durable execution + actor + 沙箱。
- 核心数据结构是事件溯源的会话日志：只追加、状态派生——持久化、任意步重放、分叉三个问题一起解决。DeepSeek Harness 的不变量"模型可见 ⟺ 已记录"，resume / fork / search / replay 在同一事件流上，会话格式有版本且不认识的事件拒绝加载；Codex 的 `rollout` / `thread-store`，从 rollout 恢复是外部兼容面。
- durable execution：每步持久化、崩溃后续跑、等待不占进程；LangGraph 的 checkpoint 与 `interrupt`，Temporal 一类引擎（activity + signal），或自己实现的最小集（落盘、重建、幂等、挂起、调度）；日志保证不漏做，幂等键保证不重做，没法幂等的工具恢复时停下来问人。
- 挂起要释放 worker，等待中的会话是容量指标；事件流从日志推前端（Codex app-server 的操作 / 事件通道），断开不影响任务；中断在步骤边界；会话隔离与按会话的预算。
- 三种交付形态：Agents API（托管 harness、你选沙箱、九家合作方、无额外费用、绑 OpenAI 模型、日志在供应商侧）、SDK（控制权在你、运行时自己搭）、自托管 harness（全部可换、多模型、自己运维）。

**落地顺序**：

1. 把会话改成 append-only 事件日志：按日志事件表每类一个事件，历史从日志派生，不再持有可变对象（[第二章](#二事件溯源的会话日志)）。
2. 做崩溃测试：在执行之后、记结果之前杀掉进程，确认恢复后不漏做、不重做（[第三章](#三durable-execution)）。
3. 挂起时释放 worker，监控「等待中的会话数」（[第四章](#四挂起唤醒事件流与会话隔离)）。
4. 前端从日志订阅，断开重连后从日志补齐（[第四章](#四挂起唤醒事件流与会话隔离)）。
5. 按会话限流与预算，日志按会话分区，敏感字段脱敏并设保留期（[第二章](#二事件溯源的会话日志)、[第四章](#四挂起唤醒事件流与会话隔离)）。
6. 按选择判据定交付形态，日志格式自己定（[第五章](#五三种交付形态)）。

## 七、自测

1. 用第一章的表解释：为什么用 FastAPI 一类 Web 框架直接写 agent 会在"用户关了页面"与"服务重启"两件事上撞墙？

   <details markdown="1"><summary>答案</summary>
   Web 框架的并发单位是请求、状态在请求生命周期里：连接断开请求就结束（任务随连接消失），进程重启内存状态清空（任务从头开始）。agent 的并发单位是会话、一次调用分钟到小时、每步要持久化——需要日志 + 可恢复的执行 + 与连接解耦的事件流，即 durable execution 的形态。详见[第一章](#一总览)、[第四章](#四挂起唤醒事件流与会话隔离)。
   </details>

2. "模型可见 ⟺ 已记录"排除了哪类实现？它让哪四个功能共用一套存储？

   <details markdown="1"><summary>答案</summary>
   排除了任何"不经日志直接塞进上下文"的做法——临时拼进去的规则、未记录的记忆注入、代码里硬拼的提示；所有进模型请求的内容都必须先成为会话事件。resume（从日志重建继续）、fork（复制前缀分叉）、search（在事件上检索）、replay（重放记录的输出而不重跑模型）共用同一个 append-only 事件流。详见[第二章](#二事件溯源的会话日志)。
   </details>

3. 工作流引擎的"确定性重放"假设与 agent 的非确定性怎么调和？

   <details markdown="1"><summary>答案</summary>
   工作流引擎重放时重新执行代码、期望做出同样的决定；模型不可复现（《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)），所以模型调用与工具执行要作为 activity——结果被记录、重放时直接用记录的结果不重跑。这正是《模型作为组件》的[《失效模式》](/llm-failure-modes-nondeterminism-hallucination-and-context.html)"录制回放"在运行时里的形态。详见[第三章](#三durable-execution)。
   </details>

4. 一个审批请求让 worker 线程阻塞等待用户点击，平均等 40 分钟。100 个并发会话需要多少 worker？正确做法是什么？

   <details markdown="1"><summary>答案</summary>
   阻塞等待下每个等待中的会话占一个 worker，100 个并发会话就要 100 个 worker 大部分在空等。正确做法：把审批请求写进日志、会话标为等待、释放 worker；用户批准后由任意 worker 重新加载会话继续。worker 数按"活跃执行中的会话"定，"等待中的会话数"单独作为容量指标。详见[第四章](#四挂起唤醒事件流与会话隔离)。
   </details>

5. 一个合规要求会话日志留在自己数据中心、且要能换模型供应商的团队，三种交付形态各排除掉哪个理由？

   <details markdown="1"><summary>答案</summary>
   Agents API 排除：日志在 OpenAI 侧、绑定 OpenAI 模型——两条都不满足。SDK 可选：日志在自己这里、LangGraph 可换模型，但运行时（持久化、挂起、事件流、隔离）要自己搭。自托管 harness（DeepSeek Harness 一类）最合：日志与运行时都在自己基础设施、多模型、全部可替换，代价是运维与跟进破坏性变更。详见[第五章](#五三种交付形态)。
   </details>

[^q0]: 传统服务毫秒级、确定性、状态在数据库、并发单位是请求、失败是异常；模型 serving 秒级、一请求进一串 token 出、状态是请求内 KV cache；agent 运行时一次调用分钟到小时、几十次模型调用与工具执行交替、控制流由模型决定运行时只给边界、每一步要持久化以便崩溃 / 重启 / 等人后续跑、可能挂起几小时等审批、执行任意工具需要沙箱、并发单位是会话（会话内串行会话间并行）、失败多是幻觉 / 死循环 / 预算耗尽 / 工具半成功而不是异常、瓶颈在 API 配额与费用、沙箱、等待中的会话数。最接近的老概念是工作流引擎 / durable execution 加 actor 加沙箱。用 Web 框架直接写会在"用户关页面任务还在跑"与"重启后从头开始"上撞墙。运行时要提供持久化与恢复、挂起与唤醒、事件流、预算与超时、沙箱管理、会话隔离。详见[第一章](#一总览)。

[^q1]: 事件溯源把模型看到与做的一切按顺序追加为不可变事件，状态从事件派生——落盘即持久化、任意步可重放到那一步看到的上下文、任意步可分叉。DeepSeek Harness 以此为架构中心：`session` 的 append-only `SessionEvent` 日志是唯一事实来源，`agent-loop` 每步从日志派生历史；不变量"模型可见 ⟺ 已记录"——任何进模型请求的东西必须能从日志重建、新的模型可见输入需要一个会话事件——排除了偷偷塞上下文，让 resume / fork / search / replay 共用一个事件流，Trajectory 视图按来源检视；会话格式有版本，不认识的事件类型拒绝加载（除标 `ignorable`）。Codex 的 `rollout` / `thread-store` 是 Rust 实现，"从 rollout 恢复会话"是外部兼容面。日志要记：用户输入、模型输出（含思考块、usage）、工具执行（含卸载定位符）、审批、上下文操作、子 agent、系统版本、卫士触发。详见[第二章](#二事件溯源的会话日志)。

[^q2]: durable execution 是工作流引擎的概念：每步的输入 / 输出 / 决定持久化，崩溃后从最后持久化点继续，等外部事件不占进程；agent 借用它时把"确定性重放"换成"重放记录的模型输出不重跑"。实现：LangGraph 的每步 checkpoint 与 `interrupt`；Temporal 一类（模型调用与工具是 activity、审批是 signal、定时器做超时降级）；或自己的最小集（日志落盘、启动时重建并从未完成步继续、幂等 id、挂起释放 worker、调度器分发会话）。三种交付：OpenAI Agents API（2026-09-10 公测）托管 harness——会话、编排、压缩、恢复、tool search、PTC、子 agent 在 OpenAI 侧，你选沙箱（托管或 Blaxel / Cloudflare / Daytona / DigitalOcean / E2B / Modal / Oracle / Runloop / Vercel），无额外费用，换到零运行时工程、付出绑 OpenAI 模型与日志在供应商侧；SDK（Agents SDK / Claude Agent SDK / LangGraph）控制权在你但运行时自己搭；自托管 harness（DeepSeek Harness）全部可换、多模型、日志在自己处、代价是运维与跟进破坏性变更。详见[第三章](#三durable-execution)、[第五章](#五三种交付形态)。
