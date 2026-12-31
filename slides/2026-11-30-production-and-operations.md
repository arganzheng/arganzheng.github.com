---
layout: slides
title: "生产化与运营：让 AI 应用可靠、可控、可持续地跑"
subtitle: "系列精华 · 七篇正文每篇一页，每篇预防一类事故"
permalink: /slides/production-and-operations.html
series: production-and-operations
date: 2026-11-30 23:30:00 +0800
author: arganzheng
description: "《生产化与运营》系列的分享用幻灯片：模型网关的七项职责、从账单到每任务成本、TTFT 到 agent 多步的延迟分解、注入 / 供应链 / 数据泄漏的五层防御、审计链与 AI Act 时间表、改动 = 发布的开关与 runbook、数据飞轮与物理世界的分批 OTA。"
theme: white
transition: slide
---

## 这个系列的三句话主张

> **四个指标并列**（质量、成本、延迟、安全）；**防御在架构不在措辞**；**改动 = 发布，依赖也会变**。

<aside class="notes" markdown="1">
总纲：/production-and-operations-for-ai-applications.html。每篇从一类事故出发。
</aside>

---

## 几篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart TB
    O1["01 模型网关"] --> O2["02 成本工程"]
    O1 --> O3["03 延迟工程"]
    O1 --> O4["04 安全"]
    O1 & O4 --> O5["05 治理与合规"]
    O2 & O3 & O4 --> O6["06 发布工程"]
    O6 --> O7["07 数据飞轮与上线"]
```

---

## 01 · 模型网关：所有调用经过的一层

**预防的事故**：key 散落、锁死供应商、无归因。**七项职责全走一层；不做业务逻辑、不改请求体、不默认语义缓存**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    subgraph APPS["十二个服务"]
        direction LR
        A1["客服"] --- A2["搜索"] --- A3["报告 agent"] --- A4["…"]
    end
    APPS -- "逻辑模型名 + 网关凭据" --> GW["<b>模型网关</b><br/>认证 · 路由 · 限流 · 归因<br/>日志 · 缓存 · 内容检查"]
    GW -- "供应商 key 只在这里" --> P1["OpenAI"] & P2["Anthropic"] & P3["自托管 vLLM"]
    GW -. "限流统一退避" .-> P1

```

<aside class="notes" markdown="1">
原文 /model-gateway-the-layer-every-call-goes-through.html。
各篇关键词：01 所有调用经过的一层——密钥 / 路由 / 归因；02 从账单到每任务成本；03 TTFT 到 agent 多步；04 注入 / 供应链 / 数据泄漏；05 审计链 / 保留 / AI Act / 内容标识；06 开关 / 钉版本 / runbook / SLO。
凭据按服务 / 租户发；限流时统一退避、不是十二服务各自重试。
</aside>

<!-- v -->

## 要点

**所有调用过网关；推理状态抽象不掉**

| 形态 | 例 |
|---|---|
| 自托管 | LiteLLM |
| 托管市场 | OpenRouter |
| 边缘 | Cloudflare AI Gateway |
| 抽象的边界 | 推理状态与缓存不能抽象掉 |


<!-- v -->


### 常见误区

- 「网关注入 request_id 到 system」——毁缓存前缀
- 「三个实例各持一个满额令牌桶」——放行量 ×3，撞供应商 429；桶放共享存储、原子预扣
- 「网关挂了就让服务直连供应商」——key 收口白做；切到另一故障域的应急网关

---

## 02 · 成本工程：从账单到每任务成本

**预防的事故**：账单吓一跳。**没有归因就没有优化——按任务看 p50/p95，长尾 5% 任务花 60% 的钱**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart TB
    B["月底账单"] -- "没归因就没优化" --> T["每次调用打标签<br/>租户 · 功能 · 版本 · 任务"]
    T --> L["按天账本"]
    L --> V["按任务看 p50/p95"]
    V --> F["5% 任务花 60% 钱"]
    F --> A["预算降级 · 缓存 · 分流 · 批处理"]

```

<aside class="notes" markdown="1">
原文 /cost-engineering-from-the-bill-to-cost-per-task.html。
</aside>

<!-- v -->

## 要点

**级联/缓存/Batch 省 50–90%；定价覆盖 p95**

| 手段 | 量级 |
|---|---|
| 级联 | 50–80% |
| 缓存输入 | 50–90% |
| Batch API | 50% |
| 长尾 | 5% 的任务花 60% |

<aside class="notes" markdown="1">
补充要点：价值 / 成本 < 3 重做；定价覆盖 p95（重度用户 5–10×）
</aside>

<!-- v -->

## 自托管还是 API

**按卡时付要过两道门槛：利用率与流量；按每成功任务成本比**

| 方案（每月 1,200 亿 token） | 卡数 | 利用率 | 每成功任务 |
|---|---:|---:|---:|
| 全走 API | 0 | — | \$0.089 |
| 按峰值全自托管 | 126 | 40% | \$0.129 |
| 夜间基线自托管 + 峰值走 API | 32 | 63% | \$0.104 |

<aside class="notes" markdown="1">
假设：\$3 / 卡时、满载 925 token/s（满载 \$0.90 / 百万 token）、API \$2、固定成本 \$64,000 / 月。
利用率门槛 = 0.90 ÷ 2 = 45%；按峰值备卡被峰谷压到 40%。
量涨十倍时基线自托管模型费更低（\$0.082），但成功率低 3 个点、转人工 \$2 一条就更贵；成功率持平才划算。
</aside>

---

## 03 · 延迟工程：从 TTFT 到 agent 的多步

**预防的事故**：用户等。**七段分解各有药；agent 延迟减步数 > 并行 > 每步更快**

![一次请求的七段分解：检索 1.2 s、排队 1 s、prefill 2.5 s、输出 3 s——用户在 4 s 已离开](/img/in-post/latency-engineering-request-breakdown.svg){: style="max-height: 400px}

<aside class="notes" markdown="1">
原文 /latency-engineering-from-ttft-to-multi-step-agents.html。
</aside>

<!-- v -->

## 要点

**七段各有药；prefill 缓存命中是最大杠杆**

| 段 | 药 |
|---|---|
| 排队 | 限流、优先级 |
| prefill | **缓存命中是最大杠杆** |
| 思考 | effort 选档，思考期间推状态 |
| decode | 输出长度约束、流式 |
| 工具 | 并行、超时 |
| 多步 | 减步数 |
| 网络 | 就近、连接复用 |

<aside class="notes" markdown="1">
补充要点：TTFT ≈ 1 s 的预算例；三个数字一起报（TTFT / TPOT / 总）
思考段在首个回答 token 之前、全部算进 TTFT；没有精确预算，`max_tokens` 只截断回答，上限靠超时加降档
</aside>

---

## 04 · 安全：注入、供应链与数据泄漏

**预防的事故**：EchoLeak、MCP 投毒。**注入链路逐环有层拦——防御在架构的五层，不在措辞**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 170}}}%%
flowchart TB
    IN["① 输入侧<br/>来源标记与分区"] --> M["模型"]
    M --> P["② 权限与沙箱四层"]
    P --> O["③ 输出处理<br/>脱敏 · 执行前检查"]
    O --> D["④ 数据流控制<br/>敏感数据不出边界"]
    D --> R["⑤ 监控与事件响应"]
    R -.->|"新链路"| IN

    classDef step fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    class IN,M,P,O,D,R step
```

<aside class="notes" markdown="1">
原文 /security-prompt-injection-supply-chain-and-data-exfiltration.html。
</aside>

<!-- v -->

## 要点

**七环链路任一环可拦——工作区要 deny**

| 事件 | 链路 | 拦在哪 |
|---|---|---|
| EchoLeak | 七环：邮件 → 检索 → 注入 → 读 → 拼 URL → 渲染 → 外传 | 任一环：权限、输出检查、CSP |
| Cursor 三 CVE | 同模式「读 → 写不该写的文件」 | 配置 / MCP 清单 / 沙箱策略 deny 写 |
| MCP 描述投毒 | 架构性 | 钉哈希、再批准、独立凭据 |


---

## 05 · 治理与合规：审计链、保留、AI Act 与内容标识

**预防的事故**：审计拿不出。**审计链是把已记下的东西串起来——还要保留、不可篡改、能导出**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart TB
    Q["这条回复依据什么给出的？"] --> O["输出 → trace_id → 事件日志"]
    O --> M["模型快照 · prompt 版本"]
    O --> R["文档 id · 当时权限"]
    O --> A["发布审批记录"]
    M & R & A --> E["审计链 = 已有记录串起来<br/>定期抽一条验证"]
    E -. "数据存留 · 供应商训练 · 内容标识" .-> Q

```

<aside class="notes" markdown="1">
原文 /governance-and-compliance-audit-retention-ai-act-and-labeling.html。
</aside>

<!-- v -->

## 要点

**审计链要完整、可保留、不可篡改、可导出**

| 法规 | 日期 | 罚则 |
|---|---|---|
| AI Act GPAI 义务 | 2026-08-02 | 1,500 万 € / 3% |
| Article 50 标识 | 2026-08 | |
| Annex III 高风险 | 2027-12-02（推迟） | |
| Annex I | 2028-08-02 | |
| 中国生成内容标识 | 2025-09-01 | |

<aside class="notes" markdown="1">
内容标识一套管线：生成时记一次共用字段（是否 AI 生成、提供者、内容编号、是否深度伪造、有无人工编辑负责），发布时按法域分流。两边结论不同：同一段对话文本，中国要显式提示，EU 只要交互告知与机器可读标记。
</aside>


---

## 06 · 发布工程：改动 = 发布

**十类改动都算发布：钉一切 + 开关三态 + kill switch 上线前就存在**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    C["任何改变模型行为的改动"] -- "改动 = 发布" --> V["不可变版本 + 标签"]
    V --> G["门禁：评测集"]
    G -- "过" --> CN["灰度：特性开关按租户 / 比例放量"]
    CN -- "正常" --> PR["production"]
    CN -- "回归" --> RB["一键回滚到上一个版本"]
    PR -. "钉快照、变更单独发" .-> V
    K["kill switch：宕机走降级"] -.-> PR

```

<aside class="notes" markdown="1">
原文 /release-engineering-for-ai-features-switches-pinning-runbooks-and-slos.html。
</aside>

<!-- v -->

## 要点

**十类改动都算发布——钉一切 + kill switch**

| 规则 | |
|---|---|
| 控制台改动 | 禁止 |
| 浮动别名 | 禁止——静默升级 |
| 灰度晋级 | 对照同期生产组，样本够才晋级 |
| 灰度回滚 | 超阈值或越权一次就回滚，不等样本 |
| 回滚 | 前确认（缓存、状态） |
| 弃用 | 是有截止日的发布 |


---

## 07 · 数据飞轮与物理世界的上线

**预防的事故**：系统不变好。**飞轮六环——bad case 进评测集不直接微调；物理发布学分批 OTA**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 180}}}%%
flowchart LR
    U["使用"] --> F["反馈"]
    F --> Q["坏例队列"]
    Q --> E["评测集"]
    E --> I["改进"]
    I --> G["门禁·灰度"]
    G --> U
    U -->|"授权·脱敏"| D["数据治理"]
    D -.-> F
    E -->|"真实对"| FT["微调"]
    FT --> G

    classDef step fill:#fff7e0,stroke:#c98a00,stroke-width:2px,color:#222
    classDef gate fill:#eef6ff,stroke:#5b8fd6,color:#222
    class U,F,Q,E,I,FT step
    class G,D gate
```

<aside class="notes" markdown="1">
原文 /data-flywheel-and-deploying-to-the-physical-world.html。
反馈全部带 trace id；微调用几千条真实对。
</aside>

<!-- v -->

## 要点

**周进评测集、月发布、季审分布**

| 节奏 | |
|---|---|
| 周 | 新用例进评测集 |
| 月 | 发布 |
| 季 | 分布变化审视 |


---

## 三句话在七篇里

| 主张 | 落点 |
|---|---|
| **四个指标并列** | 网关归因（01）、每任务成本（02）、七段延迟（03）、安全进门禁（04）——任何一个单独优化都会伤另一个 |
| **防御在架构不在措辞** | 网关不改请求体（01）、五层防御（04）、MCP 是权限主体（04）、审计链不可篡改（05） |
| **改动 = 发布，依赖也会变** | 十类算发布（06）、钉一切与探针（06）、弃用是发布（06）、分批 OTA（07） |

---

## 常见误区（一）

- 「每个服务自己拿 key 调模型」——散落、无归因、无 fallback
- 「网关做语义缓存省钱」——默认关
- 「月底看账单」——每小时归因
- 「按平均用户定价」——覆盖 p95
- 「慢就换快模型」——七段各有药
- 「加注入分类器就安全了」——五层
{: .fragments}

---

## 常见误区（二）

- 「MCP server 装了就完」——权限主体
- 「有 trace 就有审计链」——保留、不可篡改、导出
- 「AI Act 延期了停项目」——推迟的只是高风险
- 「小改动直接上」——改动 = 发布
- 「浮动别名方便」——静默升级
- 「bad case 直接微调」——学进错误
{: .fragments}

---

## 下一步

- **同一路线**：《评测、可观测与可追溯》——门禁的另一半；《模型作为组件》的《客户端工程》——客户端纪律；《工具、Agent 与 harness》的《权限、沙箱与安全边界》——沙箱与权限的 agent 侧
- **Infra 侧**：《模型服务》的《模型网关》《多租户与配额》——网关之下的路由与配额
- 原文总纲：`/production-and-operations-for-ai-applications.html`；通关自测在系列总结
