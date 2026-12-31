---
layout: post
series: model-serving-platform
title: "模型服务（05）：MaaS——一个请求怎样在多家供应商之间路由、切换和对账"
subtitle: "MaaS: Routing, Failover and Reconciliation Across Model Providers"
tags: [MaaS, LLM, Gateway, OpenRouter, LiteLLM, AI, AI-Infra]
catalog: true
date: 2026-09-29
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、LiteLLM v1.115.1 发布于本文日期之后。

MaaS（Model as a Service，模型即服务）把模型包装成按用量计费的 API。它分两种：一种自己运行推理引擎，例如 Together、Fireworks；另一种不运行模型，只把请求转给前一种，例如 OpenRouter。[《模型网关》](/model-gateway-replica-routing-and-canary.html)和[《多租户与配额》](/multi-tenancy-and-token-quotas.html)讲的是自己的集群里怎样选副本、怎样按 token 限额和计费。请求一旦要发给别的公司，情况就变了：看不到对方的 KV cache 和队列，对方跑的量化版本可能不同，用量也由对方来报。

> **`kimi-k3.1-pro` 在 OpenRouter 上有 47 个端点可选，输入标价从每百万 token 0.3 美元到 5 美元。一个 6 万 token 输入的流式请求该发给谁？[^q0] 输出到第 700 个 token 时上游断了，能不能换一家接着写，这 700 个 token 由谁付钱？[^q1] 月底各家的账单来了，怎样知道没有多收？[^q2]**

本文用到的软件版本：LiteLLM v1.115.1、vLLM v0.35.0、Kimi Vendor Verifier（提交 `2839935`）。各家的价格和规则按北京时间 2026-12-29 的官方文档和接口。

## 一、总览

### 1. 贯穿全篇的例子

一个代码助手通过聚合层调用 `kimi-k3.1-pro`。这一轮请求的输入是 60,000 token，其中 50,000 token 与上一轮相同，上一轮发给了 Moonshot 官方端点。请求把 `max_tokens`（最多输出多少 token）设为 65,536，实际的完整输出是 1,200 token，其中前 900 个是思考、后 300 个是回答。请求的大小是假设的，价格是真实报价。候选的上游端点取六个：

| 上游端点 | 量化 | 最大输出 | 输入 | 缓存读 | 缓存写 | 输出 |
|---|---|---:|---:|---:|---:|---:|
| Moonshot 官方 | mxfp4 | 943,718 | 2.00 | 0.20 | 未单列 | 10.00 |
| KT | mxfp4 | 943,718 | 0.30 | 0.15 | 未单列 | 8.00 |
| Fireworks Spot | 未公布 | 943,718 | 1.00 | 0.10 | 未单列 | 5.00 |
| Fireworks | 未公布 | 943,718 | 2.00 | 0.20 | 未单列 | 10.00 |
| Featherless | mxfp4 | 32,768 | 2.00 | 0.20 | 未单列 | 10.00 |
| Amazon Bedrock（us-east-2） | 未公布 | 128,000 | 4.00 | 0.20 | 5.00 | 20.00 |

Table: kimi-k3.1-pro 的六个上游端点（价格单位：美元 / 百万 token；OpenRouter 端点接口，北京时间 2026-12-29 查询）

- **缓存读**：输入的开头一段与之前的请求相同时，上游可以直接用存下来的 KV cache，这一段按低得多的单价收费。
- **缓存写**：有些供应商把一段输入存进缓存时按更高的单价收费，例如 Bedrock 的 5.00。表里「未单列」的端点没有给出单独的写入价，本文按普通输入价计算。

### 2. 主线

本篇跟着这个请求走。请求到来之前，先弄清一个模型名背后有哪些端点（第二章）、哪些端点可以互相替换（第三章）；请求进行中，选一个端点（第四章），失败了决定能不能换（第五章）；请求结束后，把各家报的用量换成同一种记法（第六章），再与上游账单核对（第七章）。最后把这些步骤用 LiteLLM 和两个脚本做出来（第八章）。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：一个请求在多家供应商之间的路由、切换和对账
flowchart TB
    C2["<b>两种 MaaS（第二章）</b><br/>• 自己运行模型的与聚合别人模型的<br/>• 各自控制什么、对什么负责<br/>• 端点：供应商 × 量化 × 区域 × 服务档位"]
    C3["<b>同名模型的差异（第三章）</b><br/>• 量化、上下文、最大输出、支持的参数<br/>• 对话模板和工具调用解析造成的差别<br/>• 用官方校验集决定谁能进候选"]
    subgraph RUN["请求进行中（第四、五章）"]
        direction TB
        C4["<b>选一个端点（第四章）</b><br/>• 先按硬条件过滤，再按价格、延迟、可用性选<br/>• 缓存命中后的实际价格<br/>• 同一会话留在同一家"]
        C5["<b>失败后切换（第五章）</b><br/>• 首个 token 之前：换一家重发<br/>• 输出中途：报错、重来或续写<br/>• 思考和工具调用为什么不能续写"]
        C4 -->|"选中的端点出错"| C5
    end
    subgraph BILL["请求结束后（第六、七章）"]
        direction TB
        C6["<b>统一用量（第六章）</b><br/>• 各家用量字段的口径<br/>• 按上游报的 token 数计费<br/>• 中断和切换时每一段由谁付"]
        C7["<b>与上游对账（第七章）</b><br/>• 逐请求、按天、按月三级核对<br/>• 差异从哪来、多大要追查<br/>• 怎样发现上游多报 token"]
        C6 -->|"每次尝试一条用量记录"| C7
    end
    C8["<b>实践（第八章）</b><br/>• LiteLLM：过滤、切换、流中续写<br/>• 对账脚本<br/>• 自己接多家，还是用聚合商"]
    C2 -->|"一个模型名对应多个端点"| C3
    C3 -->|"可以互相替换的端点"| C4
    C4 -->|"正常结束"| C6
    C5 -->|"失败的尝试也要记账"| C6
    C7 -.->|"多报用量的端点移出候选"| C3
    C7 -->|"用现成组件搭起来"| C8
    classDef base fill:#f5f5f5,stroke:#616161;
    classDef run fill:#e3f2fd,stroke:#1565c0;
    classDef bill fill:#fff3e0,stroke:#ef6c00;
    class C2,C3,C8 base;
    class C4,C5 run;
    class C6,C7 bill;
```

**说明**：

- **两种 MaaS**：自己运行模型的供应商能决定量化和缓存，聚合商只能决定发给谁；聚合商路由的单位是端点，不是供应商（[第二章](#二两种-maas)）。
- **同名模型的差异**：端点记录里写了量化、最大输出和支持的参数，对话模板和工具调用解析的差别要靠测试才看得出（[第三章](#三同名模型的差异)）。
- **请求进行中 ① 选一个端点**：先按硬条件过滤，再算这一次的实际花费、延迟和失败的代价；同一会话尽量留在同一家（[第四章](#四选一个端点)）。
- **请求进行中 ② 失败后切换**：客户还没收到内容时可以换一家重发；收到之后只有纯文本能续写，带思考的要从头重来（[第五章](#五失败后切换)）。
- **请求结束后 ① 统一用量**：各家的用量字段有的含缓存、有的不含，先换成互不重叠的四项再乘单价（[第六章](#六统一用量)）。
- **请求结束后 ② 与上游对账**：逐请求核 token 数、按天核金额、按月核账单，再用固定请求抽查上游有没有多报（[第七章](#七与上游对账)）。
- **实践**：LiteLLM 的切换与续写配置在模拟上游上跑一遍，再跑对账脚本，最后比较自己接多家和用聚合商（[第八章](#八实践)）。

### 3. 本文的章节安排

| 章 | 主题 | 内容 | 例子走到哪一步 |
|---|---|---|---|
| 二 | 两种 MaaS | 自己运行模型的与聚合别人模型的，各自能控制什么<br/>端点记录里有哪些字段<br/>共享端点与专用端点 | 一个模型名展开成 47 个端点 |
| 三 | 同名模型的差异 | 端点记录里看得到和看不到的差异<br/>不支持的参数是报错还是被忽略<br/>Kimi Vendor Verifier 查什么、结果怎么读 | 47 个端点过滤到 13 个 |
| 四 | 选一个端点 | 按价格选：标价、命中率、输入输出比例<br/>按延迟选：首 token 时间与输出速度<br/>按可用性选：错误率、429、熔断<br/>会话粘性<br/>三项折成一个分数，按份额随机选 | 留在官方，这一轮 0.042 美元 |
| 五 | 失败后切换 | 能不能换的分界<br/>怎样判断流断了<br/>从头重来与续写<br/>续写的条件 | 第 700 个 token 时断开 |
| 六 | 统一用量 | 各家字段的口径<br/>同一段输入的 token 数为什么会不同<br/>中断时由谁付 | 两次尝试，两条用量记录 |
| 七 | 与上游对账 | 三级核对各用什么数据<br/>差异的来源<br/>抽查上游是否多报 | 两条记录对上两家的账单 |
| 八 | 实践 | LiteLLM v1.115.1 的配置与实测<br/>对账脚本<br/>自己接多家与用聚合商的取舍 | 把上面的流程跑一遍 |
| 九、十 | 小结与自测 | 要点、落地顺序、自测题 | |

Table: 本文的章节安排

## 二、两种 MaaS

### 1. 自己运行模型的与聚合别人模型的

两种 MaaS 对外的接口一样，都是 HTTP 的 Chat Completions 或类似协议，差别在模型由谁运行：

| | 自己运行模型 | 聚合别人的模型 |
|---|---|---|
| 例子 | Moonshot 官方、Together、Fireworks、Amazon Bedrock | OpenRouter；企业内部用 LiteLLM 搭的统一入口 |
| 能决定什么 | 量化、上下文上限、副本数<br/>缓存放在哪里、保留多久 | 发给哪个端点<br/>失败后换谁、要不要续写 |
| 看得到什么 | 每个副本的队列、KV cache、显存 | 只有上游的响应：状态码、每个 chunk 到达的时间、`usage` |
| 成本是什么 | GPU 小时 | 上游的 token 账单 |
| token 数由谁数 | 自己的引擎 | 上游报，自己只能抽查 |

Table: 两种 MaaS 的对比

自己运行模型的一侧，部署和扩缩容见[《推理副本与扩缩容》](/inference-replicas-and-autoscaling.html)，副本前面的路由和配额见[《模型网关》](/model-gateway-replica-routing-and-canary.html)和[《多租户与配额》](/multi-tenancy-and-token-quotas.html)。本文后面都站在聚合这一侧。它看不到上游内部，只能从响应推断，由此有第四、五章的问题；它的成本按上游报的 token 数结算，由此有第六、七章的问题。

### 2. 端点是路由的单位

**端点**（endpoint）是聚合层能单独选中、单独计价的一个上游入口。同一家供应商对同一个模型可以开出好几个端点，区别在量化、区域和服务档位。2026-12-29 的 OpenRouter 上，`kimi-k3.1-pro` 有 31 家供应商、47 个端点，其中 Fireworks 一家占 5 个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：kimi-k3.1-pro 展开成端点（价格为输入 / 输出，美元 / 百万 token，2026-12-29 查询）
flowchart LR
    M["<b>kimi-k3.1-pro</b><br/>31 家供应商，47 个端点"]
    F["<b>Fireworks</b><br/>5 个端点"]
    K["<b>Moonshot 官方</b><br/>2 个端点"]
    O["<b>其余 29 家</b><br/>40 个端点"]
    M --> F
    M --> K
    M --> O
    F --> F1["<b>fireworks</b><br/>• 标准档位<br/>• 2.00 / 10.00"]
    F --> F2["<b>fireworks/us</b><br/>• 只用美国的机器<br/>• 2.50 / 12.50"]
    F --> F3["<b>fireworks/spot、fireworks/us/spot</b><br/>• 半价，不保证可用<br/>• 1.00 / 5.00 和 1.25 / 6.25"]
    F --> F4["<b>fireworks/ultrafast</b><br/>• 输出更快<br/>• 5.00 / 25.00"]
    K --> K1["<b>moonshotai/mxfp4</b><br/>• 标准档位<br/>• 2.00 / 10.00"]
    K --> K2["<b>moonshotai/highspeed</b><br/>• 输出更快<br/>• 4.00 / 20.00"]
    classDef model fill:#f5f5f5,stroke:#616161;
    classDef vendor fill:#e3f2fd,stroke:#1565c0;
    classDef ep fill:#fff3e0,stroke:#ef6c00;
    class M model;
    class F,K,O vendor;
    class F1,F2,F3,F4,K1,K2 ep;
```

**服务档位**（service tier）是同一家供应商对同一个模型给出的不同优先级和价格。Fireworks 的 [Spot](https://docs.fireworks.ai/guides/spot-serverless) 是标准价的一半，但只用空闲容量，高负载时吞吐可能降到零，而且不会自动转到标准档位。所以它适合离线评测和批量生成，不适合有人等着看结果的请求。

聚合层为每个端点保存一条记录，后面几章用到的字段都来自这里：

- **选谁**：`quantization`、`context_length`、`max_completion_tokens`、`supported_parameters`
- **多少钱**：`pricing` 下的 `prompt`、`completion`、`input_cache_read`、`input_cache_write`
- **现在好不好用**：`status`、`uptime_last_30m`、`latency_last_30m`、`throughput_last_30m`

### 3. 共享端点与专用端点

上面 47 个都是**共享端点**：很多客户共用一组副本，按 token 计费，客户不用管容量，但会遇到别人的高峰。另一种是**专用端点**：供应商给一个客户单独留出 GPU，按 GPU 时间计费，空着也收钱。两种端点可以放进同一张路由表，但不能只按 token 单价比较：专用端点的容量已经付过钱，多发一个请求几乎不增加花费。常见的安排是先用满专用端点，溢出的部分再发给共享端点。

## 三、同名模型的差异

### 1. 端点记录里看得到的差异

模型名相同，只说明权重出自同一个模型。下面是 47 个端点在记录里的实际差别：

| 字段 | 47 个端点的分布 | 对请求的影响 |
|---|---|---|
| 量化 | mxfp4 21 个<br/>fp4 8 个<br/>fp8 3 个<br/>bf16 1 个<br/>未公布 14 个 | 数值误差不同，长输出更容易走向不同的结果 |
| 上下文 | 46 个是 1,048,576<br/>Featherless 是 262,144 | 超出的请求会被拒绝 |
| 最大输出 | 最小 32,768（Featherless）<br/>Chutes 是 65,535 | `max_tokens` 超过上限会被拒绝或截断 |
| 结构化输出 | 3 个端点没有列出 | 限定 JSON 格式的请求不能发给它们 |
| `seed` | 16 个端点没有列出 | 固定随机种子的请求不能保证生效 |

Table: kimi-k3.1-pro 的 47 个端点在记录里的差异（OpenRouter 端点接口，北京时间 2026-12-29 查询）

**量化**是用更少的位数保存权重。表里的 mxfp4 是一种 4 位浮点格式：每 32 个数共用一个缩放系数，每个数自己只占 4 位，原理见[《浮点格式、数值稳定性与混合精度》](/floating-point-formats-and-mixed-precision.html)。位数多不等于更接近官方：Moonshot 官方端点自己标的就是 mxfp4。所以量化一栏适合用来分组比较，不适合直接当质量排序。

Chutes 的 65,535 只比例子的 `max_tokens` 少 1，照样要过滤掉。这类条件必须用数字比较，不能凭「差不多」。

### 2. 端点记录里看不到的差异

权重相同、量化相同，结果仍然可能不同，因为请求在进出模型时各经过一次转换：

- **对话模板**：把 `messages` 拼成模型训练时见过的文本格式。拼错一个特殊 token，模型照样会回答，只是变差。它怎样工作见[《从 messages 到 token》](/messages-to-tokens-chat-template.html)。
- **工具调用解析**：把模型输出的一段文本还原成 `tool_calls`。解析规则有遗漏时，模型明明调用了工具，客户收到的却是一段普通文字。见[《从 token 到响应》](/tokens-to-response-output-parsing.html)。
- **思考内容的处理**：上一轮的思考要不要带回、放在哪个字段，各家的默认行为不一样。

这些差别不会写在端点记录里，只能发请求测出来。

### 3. 不支持的参数是报错还是被忽略

把请求发给一个不支持某个参数的端点，有两种结果：报错，或者悄悄忽略。第二种更难发现：客户要求 JSON，收到的是普通文本，状态码仍是 200。

OpenRouter 的[默认行为](https://openrouter.ai/docs/guides/routing/provider-selection)是忽略。`require_parameters` 默认为 `false`，端点不支持的参数会被丢掉；`tools`、`response_format`（含结构化输出）和 `verbosity` 会优先选支持的端点，但只是偏好。要保证参数生效，得把它设成 `true`，这样不支持的端点根本不会收到请求。

### 4. 用官方校验集决定谁能进候选

[Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) 是 Moonshot 公布的一套测试，用来检查第三方部署和官方是否一致。它分两类：

- **能力评测**：图像文字识别、多模态理解、百万 token 长对话记忆、代码智能体，以及一组来自线上失败样本的单步工具调用。
- **接口检查**：参数约束、工具调用的参数是否符合 JSON Schema、格式错误的请求有没有拒绝，以及上游报的 `usage.prompt_tokens` 与标准答案是否一致。最后一项在第七章还会用到。

它公布了 12 家供应商的 K3.1 Pro 成绩，摘出其中四家：

| 供应商 | BEAM（百万 token 记忆） | DeepSWE（代码智能体） | 工具调用 |
|---|---:|---:|---:|
| Moonshot 官方 | 0.3917 | 0.755 | 0.972 |
| AWS Bedrock | 0.3893 | 0.758 | 0.973 |
| Fireworks | 0.3888 | 0.754 | 0.986 |
| DigitalOcean | 0.3934 | 未公布（TBD） | 0.980 |

Table: Kimi Vendor Verifier 的 K3.1 Pro 成绩节选（提交 2839935，2026-12-06）

**说明**：

1. **它是门槛，不是排名。** 官方自己的工具调用成绩是 0.972，在 12 家里并列最低。0.98 和 1.0 的差别不能说明谁更好，只要没有明显低于官方就算通过。
2. **成绩属于供应商，不一定属于每个端点。** 表里只写 Fireworks，没有说测的是标准档位还是 Spot。
3. **不在表里不等于质量差**，只是没有公开依据。要用这样的端点，得自己跑一遍校验集。

### 5. 例子：47 个端点过滤到 13 个

把这些条件用到例子的请求上。`max_tokens` 是 65,536，用户在等结果，并且只用有公开成绩的供应商：

| 条件 | 去掉的端点 | 剩余 |
|---|---|---:|
| 全部端点 | | 47 |
| 最大输出不小于 65,536 | Featherless、Chutes | 45 |
| 供应商在校验成绩表里 | KT、Morph 等 30 个 | 15 |
| 不是尽力而为的档位 | Fireworks 的两个 Spot 端点 | 13 |

Table: 例子的请求逐条过滤 47 个端点

OpenRouter 上的 Azure 端点对应成绩表里的 Microsoft Foundry，按同一家计算。

第二条是本例的选择，代价是价格最低的 KT 也被去掉了。对质量不敏感的批量任务可以放宽它，换来更低的价格。

## 四、选一个端点

### 1. 先过滤，再比较

选端点分两步。第一步是第三章的硬条件，不满足就不能用，便宜多少都没有意义。第二步在剩下的端点里比较价格、延迟和可用性，这三项可以互相交换：多付一点钱换更快，或者多等一会儿换更便宜。

下面这个脚本对例子的六个端点做这两步，价格就是第一章那张表：

```python title="pick_endpoint.py：过滤并按这一次的花费排序"
from dataclasses import dataclass


@dataclass
class Endpoint:
    name: str
    max_output: int
    verified: bool          # 供应商在 Kimi Vendor Verifier 的 K3.1 Pro 成绩表里
    best_effort: bool       # 没有可用性承诺的服务档位
    price_in: float         # 以下价格单位：美元 / 百万 token
    price_read: float
    price_write: float
    price_out: float
    cached: int = 0         # 预计命中缓存的 token 数
    writes_cache: int = 0   # 按缓存写单价计费的 token 数


ENDPOINTS = [
    Endpoint("Moonshot 官方", 943_718, True, False, 2.0, 0.20, 2.0, 10.0, cached=50_000),
    Endpoint("KT", 943_718, False, False, 0.3, 0.15, 0.3, 8.0),
    Endpoint("Fireworks Spot", 943_718, True, True, 1.0, 0.10, 1.0, 5.0),
    Endpoint("Fireworks", 943_718, True, False, 2.0, 0.20, 2.0, 10.0),
    Endpoint("Featherless", 32_768, False, False, 2.0, 0.20, 2.0, 10.0),
    Endpoint("Bedrock us-east-2", 128_000, True, False, 4.0, 0.20, 5.0, 20.0,
             writes_cache=50_000),
]


def cost(e, tokens_in, tokens_out):
    fresh = tokens_in - e.cached - e.writes_cache
    return (fresh * e.price_in + e.cached * e.price_read
            + e.writes_cache * e.price_write + tokens_out * e.price_out) / 1e6


def reject_reason(e, max_tokens):
    if e.max_output < max_tokens:
        return f"最大输出 {e.max_output:,} < {max_tokens:,}"
    if not e.verified:
        return "没有公开的校验成绩"
    if e.best_effort:
        return "尽力而为的档位，不用于交互请求"
    return ""


for e in sorted(ENDPOINTS, key=lambda e: cost(e, 60_000, 1_200)):
    print(f"{cost(e, 60_000, 1_200):.4f}  {e.name:<18} {reject_reason(e, 65_536) or '候选'}")
```

```text title="pick_endpoint.py 的输出"
0.0276  KT                 没有公开的校验成绩
0.0420  Moonshot 官方        候选
0.0660  Fireworks Spot     尽力而为的档位，不用于交互请求
0.1320  Fireworks          候选
0.1320  Featherless        最大输出 32,768 < 65,536
0.3140  Bedrock us-east-2  候选
```

第一列是这一次请求的花费（美元）。能用的三个端点里，留在官方最便宜。

### 2. 按价格选：算这一次的实际花费

#### 2.1 花费的公式

标价是单价，一次请求的花费还取决于命中了多少缓存、输出有多长。把 token 分成四类，每类乘自己的单价：

$$
\text{花费} = \frac{n_\text{未命中} \cdot p_\text{输入} + n_\text{读} \cdot p_\text{读} + n_\text{写} \cdot p_\text{写} + n_\text{输出} \cdot p_\text{输出}}{10^6}
$$

$$n$$ 是各类的 token 数，$$p$$ 是每百万 token 的单价。

#### 2.2 例子的花费

![同一个请求在五个端点上的花费](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-cache-cost.svg)

**说明**：

- 每一行的四格相加就是右边的合计。官方那一行的 60,000 个输入 token 分成两格，50,000 个命中缓存的只花 0.010 美元。
- 官方和 Fireworks 的标价完全相同，这一次却差 3 倍多（0.042 和 0.132），差别全部来自缓存。
- Fireworks Spot 的标价是官方的一半，这一次仍然更贵。
- KT 没有缓存也只要 0.0276，比官方命中缓存还便宜。47 个端点里这样的一共三个，另外两个是 Wafer 和 Sail Research，都是 0.0402。它们被去掉是因为第三章的校验条件，不是因为价格。
- Bedrock 首次要把 50,000 个 token 写进缓存，写入单价比普通输入还高，所以第一次最贵；以后命中时降到 0.074 美元，仍比官方的 0.042 贵。

#### 2.3 命中多少才划算

设官方命中了 $$h$$ 个 token。先不除以一百万，它的花费是：

$$
(60000-h)\times 2.00 + h \times 0.20 + 1200 \times 10.00 = 132000 - 1.8h
$$

Fireworks Spot 的花费是 66,000，令两边相等，$$h$$ = (132,000 − 66,000) / 1.8 = 36,667。KT 是 27,600，同样算出 58,000：

| 与谁比 | 对方的花费（美元） | 官方至少要命中 | 占输入的比例 |
|---|---:|---:|---:|
| Fireworks Spot | 0.0660 | 36,667 | 61% |
| KT | 0.0276 | 58,000 | 97% |

Table: 官方端点要命中多少缓存才比对方便宜（对方按没有缓存计算）

#### 2.4 需要什么数据

按价格路由需要的数据不只是价目表，还要有**这个会话上一次发给了谁、预计能命中多少**。没有逐会话的记录时，可以用端点最近一段时间的平均命中率代替。OpenRouter 用的就是后一种：它的[有效价格](https://openrouter.ai/docs/guides/providers/traffic-routing)取端点最近 30 分钟全部流量的实际平均收费，里面已经包含真实的命中率和输入输出比例。

### 3. 按延迟选：首 token 时间与输出速度

用户等待的时间由两段组成：

$$
\text{总时间} = \text{TTFT} + \frac{n_\text{输出}}{\text{输出速度}}
$$

TTFT（Time To First Token）是从发出请求到收到第一个 token 的时间。两段的重要性取决于输出长度：输出几十个 token 的工具调用，时间几乎都花在 TTFT 上；输出上千个 token，时间主要由输出速度决定。

比较时要先看清「速度」怎么算。OpenRouter 文档的例子是 TTFT 5 秒，随后 5 秒输出 500 个 token：

- 只算输出阶段：500 / 5 = 100 token/s。
- 从发出请求算起：500 / 10 = 50 token/s。OpenRouter 路由时用的是这一种。

第二种算法的结果随输出长度变化。同一个端点输出 1,200 个 token 需要 5 + 12 = 17 秒，算出来是 71 token/s。所以只能在输出长度相近的请求之间比较它，或者把 TTFT 和输出速度分开记。

需要收集的数据：

- **按端点、按输入长度分组的 TTFT**。6 万 token 的输入和 500 token 的输入不能混在一起；命中缓存和没命中也要分开，因为命中时上游可以跳过大部分输入的计算。
- **看分位数，不看平均值**。p90 是 90% 的请求都不超过的值，少数特别慢的请求会拉高平均值，却不会体现在 p50 上。OpenRouter 提供最近 5 分钟的 p50、p75、p90、p99，`preferred_max_latency` 就按它们设阈值。
- **样本数**。一个端点 5 分钟只有 20 个请求时，p99 就是其中最慢的那一个，没有参考价值。

阈值也分软硬。`preferred_max_latency` 和 `preferred_min_throughput` 只是把不达标的端点往后排，请求照样会执行；`max_price` 是硬条件，没有端点满足时请求会失败。

> [!NOTE] 例子里没有延迟数据
> 查询时 OpenRouter 端点接口的 `latency_last_30m` 和 `throughput_last_30m` 都是空值，所以本文不比较这六个端点的快慢。实际使用时，这些数据应当来自自己的请求日志。

### 4. 按可用性选：错误率、429 与熔断

#### 4.1 一次失败多花多少

一次失败的代价不只是重试。设首选端点的花费是 $$c_1$$，备用端点是 $$c_2$$，失败的概率是 $$p$$，失败那次已经花掉的钱是 $$w$$，平均花费是：

$$
\text{平均花费} = (1-p)\,c_1 + p\,(w + c_2)
$$

代入例子，假设 $$p$$ 是 1%：官方 $$c_1$$ = 0.042，备用的 Fireworks $$c_2$$ = 0.132，断在第 700 个 token 时 $$w$$ = 0.037（第六章会算）。结果是 0.99 × 0.042 + 0.01 × 0.169 = 0.0433 美元，只多 3%。这里按出错后直接换家算；如果先在官方重试一次并且成功，$$c_2$$ 还是 0.042，结果是 0.0424 美元，更便宜，什么时候该这样做见第五章。对这个请求来说，失败多花的钱不多，更大的损失是用户要重新等一遍，所以选端点时要把等待也算进去。

#### 4.2 三类失败分开统计

三类失败的处理办法不同，要分开统计：

| 类型 | 例子 | 说明什么 | 怎么处理 |
|---|---|---|---|
| 端点出错 | 5xx、超时、连接断开、中途中止 | 端点本身有问题 | 换一家，计入错误率 |
| 限流 | 429 | 端点还在工作，只是给你的额度用完了 | 短时间少发，计入 429 比例 |
| 请求出错 | 400、413、422 | 请求本身有问题 | 不重试，不计入端点的错误率 |

Table: 三类失败的含义和处理

用户自己断开也不能算作端点的错误，否则输出慢但正常的端点会被误判。

#### 4.3 熔断：暂停一段时间，再试探

错误率明显过高时，继续发请求只会让更多用户失败。**熔断**就是暂时不再向它发流量，过一段时间再放少量请求试探，成功了才恢复：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
%% 图：一个端点的熔断与恢复
flowchart TB
    C["<b>正常</b><br/>• 按份额接流量<br/>• 统计最近一段时间的错误率和 429 比例"]
    O["<b>熔断</b><br/>• 不再选它<br/>• 粘在它上面的会话换到别的端点，丢掉缓存"]
    H["<b>试探</b><br/>• 只放少量请求"]
    C -->|"错误率超过阈值，而且请求数够多"| O
    O -->|"冷却时间到"| H
    H -->|"成功"| C
    H -->|"又失败，冷却时间加长"| O
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef mid fill:#fff3e0,stroke:#ef6c00;
    class C ok;
    class O bad;
    class H mid;
```

**说明**：

- **「请求数够多」不能省。**一分钟只有 2 个请求、失败 1 个，错误率就是 50%，这时熔断多半是误判。
- **试探流量不能是零。**完全不发，就永远不知道它有没有恢复。OpenRouter 也给每个端点保留一小份流量，用来发现它变好了。
- **LiteLLM 没有单独的试探阶段**：冷却时间一到就恢复成普通候选，再失败再冷却。它的触发条件见[第八章](#12-字段的作用)。

### 5. 会话粘性

**会话粘性**是让同一个会话的后续请求留在同一个端点，目的是命中缓存。例子里官方便宜，全靠上一轮也在官方。

OpenRouter 的[做法](https://openrouter.ai/docs/guides/best-practices/prompt-caching)：

- 默认用第一条 system 消息和第一条非 system 消息算出会话标识，观察到一次缓存命中之后才开始粘住。请求里带 `session_id` 时，第一次成功后就粘住，所以多轮会话最好自己带上。
- 绑定的端点 60 分钟没有请求就失效；每次成功都会重新计时。
- 绑定的端点出错时换到下一个，不会死守。
- 只有缓存读比普通输入便宜时才启用。
- 请求里指定了 `provider.order` 时，以指定的顺序为准，不做粘性。

粘性有两层。聚合层只能保证请求回到同一个供应商；供应商内部还有很多副本，缓存只在其中几个上。所以有些供应商另外接受会话标识，例如 Fireworks 的 `x-session-affinity` 请求头，用来把请求送到同一个副本。自己接供应商时，两层都要带上。

### 6. 把三项合起来

#### 6.1 折成一个数

价格、延迟、可用性的单位不同，要先折成同一个单位才能比。常用的办法是都折成钱：

$$
\text{分数} = \text{花费} + \text{错误率} \times 8 \times \text{花费} + \text{429 比例} \times 0.02 + \text{TTFT} \times 0.01
$$

三个系数是产品选择：一次出错相当于多花 8 倍的钱，一次 429 相当于 0.02 美元，用户多等一秒相当于 0.01 美元。把例子的输入输出代进去，假设这是一个新会话，哪家都没有缓存。三个端点都通过了[第三章的过滤](#5-例子47-个端点过滤到-13-个)；花费按报价算，Bedrock 含缓存写入，错误率、429 和 TTFT 是假设的：

| 端点 | 花费 | 错误率 | 429 | TTFT | 分数 | 份额 |
|---|---:|---:|---:|---:|---:|---:|
| Fireworks | 0.1320 | 1% | 1% | 1.0 秒 | 0.1320 + 0.0106 + 0.0002 + 0.0100 = 0.1528 | 49% |
| Moonshot 官方 | 0.1320 | 0.5% | 2% | 3.0 秒 | 0.1320 + 0.0053 + 0.0004 + 0.0300 = 0.1677 | 40% |
| Amazon Bedrock | 0.3140 | 0.1% | 0 | 0.8 秒 | 0.3140 + 0.0025 + 0.0000 + 0.0080 = 0.3245 | 11% |

Table: 三个端点的分数与份额（分数越低越好；份额与分数的平方成反比）

**说明**：

- **Fireworks 和官方花费相同**，拉开差距的是等待：官方多等 2 秒，折成 0.02 美元。
- **Bedrock 最稳，份额却最小**，因为它贵一倍多；11% 的流量够用来知道它的近况。
- **系数决定排名。**把出错的倍数从 8 提到 80，官方就升到第一（0.215 对 0.248）。
- **这个分数用在还没有绑定端点的请求上。**已经粘在官方的会话有缓存，花费只有 0.042，留在原处更合算。

#### 6.2 按份额随机选

总是选分数最高的一个端点会出问题：所有流量涌向它，它变慢或返回 429，流量又一起涌向第二名。所以聚合层通常按分数分配份额，再按份额随机选。OpenRouter 的分配过程是：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：OpenRouter 默认路由怎样给端点分配流量
flowchart TB
    A["<b>候选端点</b><br/>• 已按请求里的硬条件过滤<br/>• 数据来自最近的真实流量"]
    B["<b>调整后的价格</b><br/>• 从有效价格开始<br/>• TTFT、出错、429、工具调用损坏都折成钱加上去"]
    C["<b>与输出速度一起比较</b><br/>• 更快的端点可以更贵<br/>• 离最好的端点越远，份额越小"]
    D["<b>份额</b><br/>• 每个端点至少保留一点，用来发现它变好<br/>• 指标远差于同类的触发熔断，暂停分配"]
    E["<b>按份额随机选一个</b><br/>失败后，从剩下的端点里用同样的办法再选"]
    A --> B --> C --> D --> E
    classDef s fill:#e3f2fd,stroke:#1565c0;
    class A,B,C,D,E s;
```

其中「折成钱」的意思，文档给了两个例子：错误率 1%、每次错误按 8 倍价格惩罚，调整后的价格就高约 8%；一次 429 按 2.50 美元惩罚、出现比例 0.4%，就加 0.01 美元。惩罚的倍数是产品选择，不是测量结果。自己做路由时也要定这个数：它表示你愿意为少一次失败多付多少钱。

## 五、失败后切换

### 1. 能不能换的分界

能不能换，取决于客户已经收到了什么。流式响应用 SSE（Server-Sent Events）传输：服务器先返回状态码 200 和响应头，再把内容分成一个个 chunk 发出。200 一旦发给客户就改不了，后面出错只能作为流里的一个事件告诉它。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：上游失败后的处理：按客户收到了什么来分
flowchart TB
    S["<b>上游失败</b><br/>聚合层检查已经转发给客户的内容"]
    Q1{"已经转发过<br/>模型输出？"}
    Q2{"只有普通文本，<br/>输出格式也没有限定？"}
    Q3{"有支持预填的<br/>备用端点？"}
    R1["<b>换一家重发</b><br/>• 原样发送请求<br/>• 客户感觉不到，只是等得久一点"]
    R2["<b>报错</b><br/>• 流里发错误事件，然后结束<br/>• 客户端丢弃已收到的部分，从头重来"]
    R3["<b>续写</b><br/>• 把已输出的文本带给备用端点<br/>• 从断点接着写"]
    S --> Q1
    Q1 -->|"没有"| R1
    Q1 -->|"有"| Q2
    Q2 -->|"不是：有思考、工具调用或限定了 JSON"| R2
    Q2 -->|"是"| Q3
    Q3 -->|"没有"| R2
    Q3 -->|"有"| R3
    classDef ok fill:#e8f5e9,stroke:#2e7d32;
    classDef bad fill:#ffebee,stroke:#c62828;
    classDef q fill:#fff3e0,stroke:#ef6c00;
    class R1,R3 ok;
    class R2 bad;
    class Q1,Q2,Q3 q;
```

这条分界可以往后推：聚合层晚一点把 200 和第一个 chunk 发给客户，就能多留一段可以悄悄换家的时间，代价是客户更晚收到响应。反过来，OpenRouter 在上游返回响应头时就[提交 200](https://openrouter.ai/docs/api/reference/streaming)，即使一个 token 都还没有。它的客户端要多处理一种情况：状态码是 200，流里的第一个也是唯一一个事件就是错误。

### 2. 怎样判断流断了

连接关闭不代表正常结束。正常结束的 Chat Completions 流有两个标志：最后一个内容 chunk 带有 `finish_reason`，随后是 `data: [DONE]`。没有收到 `finish_reason` 连接就关了，说明输出不完整。要识别的情况有四种：

| 现象 | 判断方法 |
|---|---|
| 上游明确报错 | chunk 里有顶层的 `error` 字段；OpenRouter 还会把 `finish_reason` 设为 `"error"` |
| 连接提前关闭 | 流结束时没有见过 `finish_reason` |
| 一直没有首 token | 从发出请求起计时，超过首 token 超时 |
| 输出到一半停住 | 从上一个 chunk 起计时，超过 chunk 间隔超时 |

Table: 流中断的四种现象和判断方法

后两种要设两个不同的超时。推理模型处理 6 万 token 的输入，等十几秒才有第一个 token 可能是正常的；已经开始输出后停十几秒，多半是出了问题。

### 3. 例一：带思考的请求，从头重来

例子的请求发给了官方端点，第 700 个 token 时连接断开。此时客户收到的全是思考内容，回答一个字都还没有。它不能续写，原因是没有办法让另一家「从第 700 个思考 token 接着想」：

- 思考通常不是普通的输出文本。有的供应商只返回摘要或加密后的内容，有的要求原样带回自己签发的字段，换一家不认识。
- Moonshot 的 [Partial Mode](https://platform.kimi.ai/docs/guide/use-partial-mode-feature-of-kimi-api) 可以从给定的回答开头接着写，但要带上完整的 `reasoning_content`。它的文档也说明，如果断在思考阶段，回答还是空的，续写等于从头开始。
- Anthropic 的[流恢复说明](https://platform.claude.com/docs/en/build-with-claude/streaming)写明，思考和工具调用的内容块不能部分恢复。

所以只能丢掉 700 个 token，从头再来。由谁发起，看思考内容有没有转发给客户：已经转发了，聚合层要先报错，由客户端重新请求；还压在聚合层手里，聚合层可以自己重来。去哪里重来有两种选择：

| 重来的地方 | 命中缓存 | 第二次的花费（美元） | 什么时候选 |
|---|---:|---:|---|
| 再试一次官方 | 50,000 | 0.042 | 偶然断开：错误率正常，状态也正常 |
| 换到 Fireworks | 0 | 0.132 | 端点有问题：连续失败，或已经熔断 |

Table: 例一从头重来的两种选择

**先在原来的端点重试一次，仍然失败再换**，对长输入的会话更划算，因为缓存还在那里。反过来，输入很短时缓存省不了多少，直接换家更快。后面的图和账本都按第二行画：官方已经熔断，换到 Fireworks。

### 4. 例二：不带思考的纯文本，接着写

换一个请求：用 DeepSeek V4.1 Flash 翻译一篇文档，关闭思考，输入 4,000 token，完整输出 1,200 token，同样断在第 700 个。首选 Fireworks，备用是 DeepSeek 官方，两边都是 1214 版本。

续写靠的是**预填**（assistant prefill）：在 `messages` 末尾加一条 `role` 为 `assistant` 的消息，内容是已经输出的文本，让模型从它的结尾接着写，而不是另起一段回答。

![两个例子里两次尝试的输入、输出与花费](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-failover-two-examples.svg)

**说明**：

- 红色虚线是断点。例一的第二次尝试从最左边重新开始，前 700 个 token 白写了；例二的第二次尝试从虚线处开始，客户看到的是连续的 1,200 个 token。
- 例二的黄色格子是续写的代价：已输出的 700 个 token 变成了第二家的输入，要按输入价再付一次。
- 价格取两家在北京时间 2026-12-29 公布的数字，恰好相同：输入 0.15、输出 0.60 美元 / 百万 token。DeepSeek 官方这一档是非高峰价，高峰时段是它的两倍。

例二续写的总花费是 0.001020 + 0.001005 = 0.002025 美元；从头重来是 0.001020 + 0.001320 = 0.002340 美元。续写省了 13%，更重要的是省掉了重新生成 700 个 token 的时间，客户已经看到的文字也不用撤回。输入越长，省钱的比例越小，因为两种办法都要把整段输入再付一次。

### 5. 续写的条件

各家和各个引擎对预填的支持不一样：

| 上游 | 怎样表示「接着写」 | 限制 |
|---|---|---|
| DeepSeek 官方 | 最后一条消息加 `prefix: true` | Beta 功能，要用 `https://api.deepseek.com/beta` |
| Moonshot 官方 | 最后一条消息加 `partial: true` | 思考模式要带回 `reasoning_content` |
| vLLM v0.35.0 | 请求里加 `continue_final_message: true`，并把 `add_generation_prompt` 设为 `false` | 是整个请求的参数，不在消息里 |
| Claude 4.5 及更早 | 最后一条消息直接用 `assistant` 角色 | |
| Claude 4.6 及以后 | 不支持预填；加一条用户消息，让模型从断点继续 | 模型可能重复或改写开头 |

Table: 几种上游续写的写法

同一个意思有四种写法，写错了通常不报错：不认识 `prefix` 的端点会忽略它，从头写一份新回答。客户就会看到 700 个 token 之后又接了一篇完整的译文。第八章会实测这种情况。所以一个端点能不能续写，要先用一个短请求验证，再写进配置。

除此之外还有三类输出，即使支持预填也不要续写：

- **工具调用**：参数是一段 JSON，前半段由一家生成、后半段由另一家生成，拼出来可能通不过校验，却会真的执行。
- **限定格式的输出**：约束解码从头开始跟踪语法状态，第二家不知道前文已经写到语法的哪一步。
- **不同的模型或版本**：前后两段的用词和判断可能不一致，合同、代码这类内容尤其明显。

> [!NOTE] 同一家供应商的断线续传
> 续写解决的是「上游停了」。如果上游还在生成、只是连接断了，可以重新连上去继续读。OpenAI 的 Responses API 以 background 模式创建的响应，可以用 `starting_after` 从某个事件之后继续接收。这只在同一家有效，不需要重新生成，也没有重复付费。

## 六、统一用量

### 1. 各家字段的口径

`usage` 是上游在响应末尾报的 token 数，也是计费的依据。各家的字段名不同，含义也不同。例子的请求如果有四家都算出同样的 token 数，它们会这样报：

![四家用量字段与统一记法的对应](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-usage-fields.svg)

**说明**：

- 最上面一行是统一记法，几个格子互不重叠，可以直接乘单价。例子没有缓存写，图里省略了这一项。
- 灰色格子是合计，已经包含下面的彩色格子。
- Anthropic 和 OpenAI 都有一个叫 `input_tokens` 的字段，前者是 10,000，不含缓存；后者是 60,000，含缓存。
- 输出一侧要小心 Gemini：`candidatesTokenCount` 不含思考，要加上 `thoughtsTokenCount` 才是全部输出。另外三家的合计已经包含思考，再加一次就重复了。

换算写成代码只有几行，四家得到同样的结果：

```python title="normalize.py：把四家的 usage 换成同一种记法"
def anthropic(u):
    return {"fresh": u["input_tokens"], "read": u["cache_read_input_tokens"],
            "write": u["cache_creation_input_tokens"], "out": u["output_tokens"]}


def openai_responses(u):
    d = u["input_tokens_details"]
    read, write = d["cached_tokens"], d.get("cache_write_tokens", 0)
    return {"fresh": u["input_tokens"] - read - write, "read": read,
            "write": write, "out": u["output_tokens"]}


def deepseek(u):
    return {"fresh": u["prompt_cache_miss_tokens"], "read": u["prompt_cache_hit_tokens"],
            "write": 0, "out": u["completion_tokens"]}


def gemini(u):
    read = u.get("cachedContentTokenCount", 0)
    return {"fresh": u["promptTokenCount"] - read, "read": read, "write": 0,
            "out": u["candidatesTokenCount"] + u.get("thoughtsTokenCount", 0)}


print(anthropic({"input_tokens": 10_000, "cache_read_input_tokens": 50_000,
                 "cache_creation_input_tokens": 0, "output_tokens": 1_200}))
print(openai_responses({"input_tokens": 60_000, "output_tokens": 1_200,
                        "input_tokens_details": {"cached_tokens": 50_000}}))
print(deepseek({"prompt_cache_miss_tokens": 10_000, "prompt_cache_hit_tokens": 50_000,
                "completion_tokens": 1_200}))
print(gemini({"promptTokenCount": 60_000, "cachedContentTokenCount": 50_000,
              "candidatesTokenCount": 300, "thoughtsTokenCount": 900}))
```

```text title="normalize.py 的输出"
{'fresh': 10000, 'read': 50000, 'write': 0, 'out': 1200}
{'fresh': 10000, 'read': 50000, 'write': 0, 'out': 1200}
{'fresh': 10000, 'read': 50000, 'write': 0, 'out': 1200}
{'fresh': 10000, 'read': 50000, 'write': 0, 'out': 1200}
```

口径弄反的后果可以算出来，按官方端点的价格：

- 把 OpenAI 的字段当成 Anthropic 的，60,000 全按未命中算，缓存再加一次：0.12 + 0.01 + 0.012 = 0.142 美元，是正确值 0.042 的 3.4 倍。
- 把 Anthropic 的字段当成 OpenAI 的，未命中 = 10,000 − 50,000 = −40,000，金额会变小甚至变成负数。

所以归一之后要加两条检查：每一项都不小于 0；未命中、缓存读、缓存写三项之和等于输入总数。

字段的准确含义以各家文档为准：[Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)、[OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching)、[DeepSeek](https://api-docs.deepseek.com/api/create-chat-completion)、[Gemini](https://ai.google.dev/api/generate-content)。Moonshot 的口径与 OpenAI 相同：`prompt_tokens` 是总数，`cached_tokens` 和 `cache_write_tokens` 是它的一部分。

### 2. 同一段输入的 token 数为什么会不同

同一个模型换一家供应商，tokenizer 相同，`usage` 里的输入 token 数仍然可能不同：

- **对话模板不同**：角色标记、生成提示的写法多几个少几个。Kimi Vendor Verifier 检查 `prompt_tokens` 时，对开源引擎的期望值就比官方平台多 3 个。
- **供应商加了内容**：系统提示、安全说明、工具定义的包装，都会算进输入。
- **舍入**：OpenAI 在 GPT-5.6 之前的模型上，`cached_tokens` 向下取整到 128 的倍数。50,000 会报成 49,920，少掉的 80 个看起来像未命中。
- **图像**：一张图折合多少 token，取决于缩放和切块的办法。

换成另一个模型，tokenizer 也变了，token 数更没有可比性。所以比较两个模型的价格不能只比每百万 token 的单价，要用同一批真实请求分别数出 token 再算总价。

计费用上游报的数，不用自己数的。自己用 tokenizer 数出来的只适合两种用途：请求到来时估算预扣额度，以及抽查上游。预扣和结算的做法见[《多租户与配额》](/multi-tenancy-and-token-quotas.html#四预扣与结算)。

### 3. 中断时由谁付

正常结束时，上游按 `usage` 收聚合商，聚合商按 `usage` 收客户。中断时 `usage` 往往收不到，两边的规则就分开了。

#### 3.1 客户付给聚合商

下面是 OpenRouter 的规则，客户付的钱按例一（官方端点、断在第 700 个 token）计算：

| 情形 | 客户付什么 | 例一的金额（美元） |
|---|---|---:|
| 上游中途出错，流以错误结束 | [不收模型的 token 费](https://openrouter.ai/docs/guides/features/zero-completion-insurance)，即使上游向 OpenRouter 收了钱 | 0 |
| 没有任何输出，也没有结束原因 | 同上 | 0 |
| 客户主动断开 | 断开前送达的输出；输入通常按未命中缓存的价格算 | 0.127 |
| 正常结束 | 按 `usage` | 0.042 |

Table: OpenRouter 在四种情形下向客户收的钱

第三行比正常结束还贵，原因是缓存命中数通常在流的末尾才报。客户一断开，OpenRouter 就中止上游，这个数再也收不到，只好按没有命中计算：60,000 × 2.00 + 700 × 10.00，再除以一百万，等于 0.127 美元。Gemini 的多数模型是例外，OpenRouter 会在后台最多等 10 秒，收到缓存数就按缓存价算。所以长输入的请求，**快写完时取消未必省钱**。

#### 3.2 聚合商付给上游

上游一侧的规则更不统一：

- **能不能中止**：有的上游在连接关闭后停止生成，有的会继续跑完。OpenRouter 的文档把 Amazon Bedrock、Groq、Google 列为不支持中止。用自己的密钥调用这类上游，断开后它可能按完整输出收费。
- **自己出错时收不收**：已经生成的部分收不收钱，本文没有找到各家的明文规定。Fireworks 只说明响应里的 `usage` 是计费的依据。稳妥的做法是先按「会收」记一笔待核对的金额，等账单来了再确认。

#### 3.3 例一的两次尝试

| 尝试 | 上游最多收 | 经 OpenRouter 时客户付 | 自己接供应商时付 |
|---|---:|---:|---:|
| 第一次：官方，断开 | 0.037 | 0 | 0.037 |
| 第二次：Fireworks，从头重来 | 0.132 | 0.132 | 0.132 |
| 合计 | 0.169 | 0.132 | 0.169 |

Table: 例一两次尝试的费用由谁付（美元；上游对断开的部分按「会收」计算）

第一次的 0.037 由三项组成：10,000 × 2.00 = 20,000，50,000 × 0.20 = 10,000，700 × 10.00 = 7,000，加起来除以一百万。

### 4. 每次尝试一条记录

一个客户请求可能对应多次上游调用。账本要以**尝试**为单位，不能以请求为单位，否则失败的那次没有地方记，月底对不上。一条记录至少要有这些字段：

- **关联**：客户请求 id、第几次尝试、上游返回的请求 id。上游 id 有时在响应体里，有时在响应头里，失败的尝试也要记。
- **定价条件**：端点、模型版本、服务档位、区域、请求开始和结束的时间。有高峰价的供应商要靠时间才能算出单价。
- **用量**：归一后的四项，加上上游原始的 `usage`。原始数据要留着，换算规则写错时可以重算。
- **状态**：正常、上游错误、客户取消；用量是上游报的，还是自己估的。

例一的账本是两条，各自去和自己的上游账单核对：

![例一：一个请求留下两条账](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-attempt-ledger.svg)

**说明**：

- 第一条的用量是自己估的，因为流断了，没有收到 `usage`。金额先记 0.037，等官方账单来了再确认。
- 向客户收钱看请求，向上游付钱看尝试。经 OpenRouter 时客户只付第二次；自己接供应商时两次都付。

## 七、与上游对账

### 1. 三级核对

对账是拿自己的账本和上游的记录比较，从细到粗分三级。每一级能发现的问题不一样：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：与上游对账的三级核对
flowchart TB
    A["<b>逐请求：核 token 数</b><br/>• 用上游请求 id 一一对应<br/>• 四项用量应当完全相等<br/>• 发现：漏记的尝试、口径错误、上游多报"]
    B["<b>按天：核用量和金额</b><br/>• 按端点、模型、档位汇总<br/>• 两边用同一个时区切天<br/>• 发现：单价配错、整批请求没有记录"]
    C["<b>按月：核账单</b><br/>• 加上折扣、赠送额度、最低消费、税<br/>• 发现：合同条款没有生效"]
    A -->|"数量对上了"| B
    B -->|"金额对上了"| C
    classDef s fill:#fff3e0,stroke:#ef6c00;
    class A,B,C s;
```

能做到哪一级，取决于上游给什么数据：

| 上游 | 数据来源 | 粒度 | 要注意 |
|---|---|---|---|
| Fireworks | [`firectl billing export-metrics`](https://docs.fireworks.ai/accounts/exporting-billing-metrics) | 逐事件，含缓存拆分 | 只有数量，没有金额；一次最多导出 31 天 |
| Together | [`GET /v1/org/billing/usage`](https://docs.together.ai/reference/org-billing-usage) | 小时或天 | 按 UTC；当月最多滞后 1 小时，历史月份最多 24 小时 |
| Anthropic | [用量与费用 API](https://platform.claude.com/docs/en/manage-claude/usage-cost-api) | 用量到分钟，费用只到天 | 用量约 30 分钟后可查；Priority Tier 的费用不在里面 |
| OpenRouter | 每个响应的 `usage.cost`，以及按生成 id 查询 | 逐请求 | `usage_is_estimated` 为真时，用量或价格是估的 |

Table: 四家可以用来对账的数据

Fireworks 的导出是逐事件的，但列里没有请求 id，只能靠时间、模型和 token 数去配对。没有 id 可用时，逐请求这一级就退化成按小时比较总量。

### 2. 差异从哪来

对不上时先排除下面这些正常原因，再去怀疑上游：

| 原因 | 表现 | 处理 |
|---|---|---|
| 时区不同 | 每天都差一点，按月合计正常 | 两边都按 UTC 切天 |
| 还没到账 | 最近几小时少，过一天就齐了 | 只核对两天前的数据 |
| 失败的尝试 | 上游多出一些短输出的请求 | 按尝试记账，状态标为错误 |
| 缓存拆分丢失 | 输入总数相同，金额偏高 | 检查归一代码，再检查上游的缓存计价 |
| 高峰价 | 只有某些时段金额翻倍 | 单价表带上时间段 |
| 逐条舍入 | 金额差在百万分之几美元 | 用原始 token 数累加，最后再舍入 |
| 账单级项目 | 按天对得上，按月对不上 | 单独列出折扣、额度、充值手续费和税 |

Table: 对账差异的常见来源

高峰价有现成的例子：[DeepSeek 官方](https://api-docs.deepseek.com/quick_start/pricing)在北京时间工作日 9:00–12:00 和 14:00–18:00 按高峰价收费，是其他时段的两倍，中国的法定节假日全天算非高峰。单价表里只存一个数字，工作日的账一定对不上。

下面五个请求是第八章对账脚本的输入，按两种时区切天，结果不同：

![同一批请求按北京时间和 UTC 切天的结果](/img/in-post/maas-multi-provider-routing-failover-and-reconciliation-day-boundary.svg)

**说明**：m-03 在北京时间 12-30 的 07:40 结束，换成 UTC 是 12-29 的 23:40。它花了 0.026 美元，所以两种切法在 12-29 这一天正好差 0.026（0.194 和 0.220）。

**差多少要追查**：逐请求这一级不设容忍度。token 数是整数，两边又来自同一个 `usage`，差 1 个都说明某处有问题，只有状态为错误或取消的尝试例外。金额这一级，用两边相同的 token 数重算之后，剩下的差只应来自舍入。

### 3. 上游多报 token

两边的 `usage` 完全一致，也只说明上游的说法前后一致，不能证明它数得对。

#### 3.1 输入多报

2026-11-05 的论文[《What the Middleman Delivers》](https://arxiv.org/abs/2611.07650)测了 20 家提供 GPT-6 Astra 和 Claude Opus 5 的中转服务（relay），把相同的请求同时发给官方和中转：

- 5 家报的输入 token 比官方多约 4,200 到 60,000 个。其中一道题官方报 36 个，两家中转报 4,416 个，里面 4,224 个标成缓存命中。
- 6 家可以查余额。扣款与「报出的用量 × 标价」一分不差，说明多报的部分会真的收钱。同时属于这 6 家和上面 5 家的只有 1 家，另外 4 家有没有多收无法确认。
- 作者没有认定这是欺诈。固定多出一段、又大多命中缓存，符合「中转加了一段系统提示」的样子，但只改报数也能得到同样的结果。
- 20 家不是随机抽样，不能推算整个市场的比例。

#### 3.2 输出被悄悄变长

输出一侧更难查，因为输出本来就有长有短。另一篇论文[《The More It Says, the More You Pay》](https://arxiv.org/abs/2609.20370)研究供应商悄悄让模型多说话的情况：每道题发两次，一次是原样，一次加上「请写长一点」的要求。正常的服务第二次会明显变长；已经被动过手脚的，输出本来就很长，再要求也长不了多少。它用 20 道题检查了 15 家服务，7 家出现可疑信号。作者同样说明，这不能证明供应商故意为之。

### 4. 用固定请求抽查

这两篇论文的办法可以直接用在日常运行里：

1. **准备一组固定请求**，十几条就够，覆盖短输入、长输入、带工具、带图像。
2. **先发给模型的官方端点**，记下每条的输入 token 数，作为标准值。有公开标准值的直接用，例如 Kimi Vendor Verifier 的 `prompt_tokens` 用例。
3. **每天发给每个候选端点**，比较输入总数（未命中 + 缓存读 + 缓存写）。只比较总数，因为缓存命中数本来就会变。
4. **差几个 token** 多半是对话模板不同，记下这个固定差值；**差几百上千个**，或者差值突然变化，就停用并询问供应商。
5. **输出不能逐条比**。看同一组请求的输出长度分布，与官方相比有没有整体变长。

抽查要混在正常流量里发，不要用专门的账号或明显的测试内容，否则上游可以区别对待。发现多报的端点回到第三章，从候选里去掉。

## 八、实践

### 1. LiteLLM：过滤、切换与续写

#### 1.1 配置

[LiteLLM](https://github.com/BerriAI/litellm/releases/tag/v1.115.1) 是开源的多供应商调用库，也可以作为网关运行。下面用它的 `Router` 做第五章的例二，首选 Fireworks、备用 DeepSeek 官方。`api_base` 指向两个本地的模拟上游，所以不需要密钥，也不联网。去掉 `api_base`、换上真实密钥，就是线上配置。

模拟上游把例二缩小到百分之一：完整输出是 12 个词，Fireworks 写完第 7 个词就断开连接，不发 `finish_reason`。

<div class="code-tabs" data-labels="router_demo.py|mock_upstream.py" markdown="1">

```python title="router_demo.py"
import asyncio

import litellm
import openai
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger

import mock_upstream as upstream

litellm.suppress_debug_info = True
ROWS = []                                      # 账本：每次尝试一行
MODEL = "accounts/fireworks/models/deepseek-v4p1-flash-1214"
PRICE = {"input_cost_per_token": 0.15e-6, "output_cost_per_token": 0.60e-6}


class Ledger(CustomLogger):
    def row(self, status, kwargs, response_obj):
        log = kwargs.get("standard_logging_object") or {}
        usage = (kwargs.get("combined_usage_object")
                 or getattr(response_obj, "usage", None))
        tokens = "无"
        if usage:
            tokens = f"{usage.prompt_tokens} / {usage.completion_tokens}"
        ROWS.append(f"{status} 端点={log.get('model_id')} 输入/输出={tokens}")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.row("成功", kwargs, response_obj)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.row("失败", kwargs, response_obj)


def make_router(continuation):
    return Router(
        model_list=[
            {
                "model_name": "v4.1-flash",
                "litellm_params": {
                    "model": f"fireworks_ai/{MODEL}",
                    "api_base": "http://127.0.0.1:8101",
                    "api_key": "sk-local",
                    "timeout": 600,
                    "stream_ttft_timeout": 20,
                    **PRICE,
                },
                "model_info": {"id": "fireworks", "max_input_tokens": 1_000_000},
            },
            {
                "model_name": "v4.1-flash-backup",
                "litellm_params": {
                    "model": "deepseek/deepseek-flash",
                    "api_base": "http://127.0.0.1:8102/beta",
                    "api_key": "sk-local",
                    **PRICE,
                },
                "model_info": {"id": "deepseek", "supports_assistant_prefill": True},
            },
        ],
        fallbacks=[{"v4.1-flash": ["v4.1-flash-backup"]}],
        num_retries=0,
        cooldown_time=30,
        enable_pre_call_checks=True,
        optional_pre_call_checks=["session_affinity"],
        enable_mid_stream_fallback_continuation=continuation,
    )


async def ask(scene, continuation=True, **params):
    router = make_router(continuation)
    upstream.RECEIVED.clear()
    ROWS.clear()
    text, result = "", "正常结束"
    try:
        stream = await router.acompletion(
            model="v4.1-flash",
            messages=[{"role": "user", "content": scene}],
            stream=True,
            max_tokens=50,
            metadata={"session_id": "s-1"},
            **params,
        )
        async for chunk in stream:
            if chunk.choices:
                text += chunk.choices[0].delta.content or ""
    except openai.APIError as error:
        result = f"报错 {type(error).__name__}"
    await asyncio.sleep(2)                     # 等异步账本写完
    print(f"{scene}，续写{'开' if continuation else '关'} {params or ''}")
    print(f"    客户端：{result}，{len(text.split())} 个词：{text.strip()}")
    for body in upstream.RECEIVED:
        last = body["messages"][-1]
        print(f"    备用端点收到：max_tokens={body['max_tokens']}，最后一条={last}")
    for row in ROWS:
        print(f"    账本：{row}")


async def main():
    upstream.start("fireworks", 8101)
    upstream.start("deepseek", 8102)
    litellm.callbacks = [Ledger()]
    await ask("503")
    await ask("text", continuation=False)
    await ask("text")
    await ask("thinking")
    await ask("text", response_format={"type": "json_object"})
    await ask("no-prefix-support")


asyncio.run(main())
```

```python title="mock_upstream.py"
"""两家模拟上游，只监听 127.0.0.1。完整回答是 12 个词，fireworks 写完第 7 个词就断开。"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORDS = [f" w{i}" for i in range(1, 13)]
RECEIVED = []                                  # deepseek 收到的请求体


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, delta, finish=None, **extra):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        body = {"id": f"chatcmpl-{self.server.name}", "created": 0, "model": "m",
                "object": "chat.completion.chunk", "choices": [choice], **extra}
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        scene = body["messages"][0]["content"]
        if self.server.name == "fireworks" and scene == "503":
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.server.name == "fireworks":
            if scene == "thinking":
                self.send({"role": "assistant", "reasoning_content": "hmm"})
            for word in WORDS[:7]:
                self.send({"content": word})
            return                             # 没有 finish_reason，没有 [DONE]
        RECEIVED.append(body)
        last = body["messages"][-1]
        done = len(last["content"].split()) if last.get("prefix") else 0
        if scene == "no-prefix-support":
            done = 0                           # 忽略 prefix，从头写
        for word in WORDS[done:]:
            restarted = last.get("prefix") and not done
            self.send({"content": word.upper() if restarted else word})
        self.send({}, finish="stop")
        usage = {"prompt_tokens": 100, "completion_tokens": 12 - done,
                 "total_tokens": 112 - done}
        self.send({}, choices=[], usage=usage)
        self.wfile.write(b"data: [DONE]\n\n")


def start(name, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Upstream)
    server.name = name
    threading.Thread(target=server.serve_forever, daemon=True).start()
```

</div>

#### 1.2 字段的作用

用到的字段，都在 v1.115.1 的源码里核对过：

- `fallbacks`：首选的模型组失败后，换到哪个模型组。同一个 `model_name` 下可以放多个部署，它们先互相重试。
- `num_retries`：同一个模型组内重试几次。不设时默认 2，这里设 0 是为了让结果好读。
- `stream_ttft_timeout`：首 token 超时。`stream_timeout` 是流的读超时。对应第五章的两个超时。
- `cooldown_time`：端点被熔断后多少秒不再使用，默认 5。默认的触发条件是：收到 429；当前这一分钟里至少 5 个请求、失败超过一半；或者收到 401、404 这类重试也没用的错误。模型组里只有一个部署时，前两条不触发，第三条仍然触发；另有一条兜底：这一分钟里至少 1000 个请求、而且全部失败，单个部署也会熔断。
- `optional_pre_call_checks: ["session_affinity"]`：按 `metadata` 里的 `session_id` 做会话粘性。给同一组里的三个部署一共发 30 次、`session_id` 相同：不开时分布是 8、8、14，打开后 30 次都在同一个上。
- `enable_pre_call_checks`：按 `max_input_tokens` 去掉装不下输入的部署。它**不检查最大输出**：把一个部署的 `max_output_tokens` 设成 32,768，再发 `max_tokens` 为 65,536 的请求，30 次里仍有 18 次选中它。第三章按最大输出过滤的条件要自己加。
- `enable_mid_stream_fallback_continuation`：打开流中续写，默认关闭，只对异步调用有效。作为网关运行时，同名字段写在 `router_settings` 里。
- `supports_assistant_prefill`：声明这个部署支持预填，没有声明或查不到的不会被选来续写。

#### 1.3 六个场景的结果

在 macOS 12、Python 3.12、LiteLLM v1.115.1 上运行 `router_demo.py`，六个场景的结果是：

| 场景 | 续写开关 | 客户收到 | 备用端点收到 | 账本（输入 / 输出 token） |
|---|---|---|---|---|
| 首选返回 503 | 开 | 完整的 12 个词 | 原请求 | Fireworks 失败：无<br/>DeepSeek 成功：100 / 12 |
| 纯文本，中途断开 | 关 | 7 个词，然后报错 | 没有收到 | Fireworks 失败：8 / 14 |
| 纯文本，中途断开 | 开 | 连续的 12 个词 | 原请求加 7 个词的预填，`max_tokens` 从 50 减到 36 | Fireworks 失败：8 / 14<br/>DeepSeek 成功：108 / 19 |
| 先输出思考，再断开 | 开 | 7 个词，然后报错 | 没有收到 | Fireworks 失败：8 / 16 |
| 限定 JSON 格式，中途断开 | 开 | 7 个词，然后报错 | 没有收到 | Fireworks 失败：8 / 14 |
| 备用端点不认识 `prefix` | 开 | 7 个词，接着又是完整的 12 个词 | 与第三行相同 | Fireworks 失败：12 / 14<br/>DeepSeek 成功：112 / 26 |

Table: LiteLLM 在六种场景下的切换行为（模拟上游，实际运行的结果）

**说明**：

- 第一、三行是第五章流程图里的「换一家重发」和「续写」，第二、四、五行是「报错」。
- 断开的那次没有收到 `usage`，8 / 14 是 LiteLLM 用自己的 tokenizer 估的。`max_tokens` 减掉的 14 也是这个估计值。
- **续写成功的那一条是两段之和**：108 / 19 = 估计的 8 / 14 + DeepSeek 报的 100 / 5。它记在 DeepSeek 名下，而 Fireworks 失败的那条又单独记了一次。直接把账本的行加起来，断开的部分会算两遍；拿 108 / 19 去和 DeepSeek 对账，也一定对不上。自己写账本回调时，要从合并后的数里减掉失败的那条。
- 最后一行是声明错了的后果。配置里写着支持预填，实际的端点却忽略了它，LiteLLM 发现不了，客户收到重复的内容。

> [!WARNING] vLLM 部署容易遇到最后一种情况
> LiteLLM 发出的是 `prefix: true`，而第五章的表里，vLLM 要的是 `continue_final_message`。

### 2. 对账脚本

脚本的输入是两份记录：自己的账本和上游导出的用量。`m-01`、`f-01` 就是例一的两次尝试，其余几条各放进一种差异。所有记录都是为演示构造的。

```python title="reconcile.py：逐请求和按天对账"
from collections import defaultdict
from datetime import datetime, timedelta, timezone

UTC, BEIJING = timezone.utc, timezone(timedelta(hours=8))
FIELDS = ("fresh", "read", "out")
PRICE = {                                      # 美元 / 百万 token：未命中输入、缓存读、输出
    "moonshot": (2.0, 0.20, 10.0),
    "fireworks": (2.0, 0.20, 10.0),
}

# 自己的账本：每次尝试一条。error 表示这次尝试以错误结束，token 数是自己估的
OURS = [
    # 上游请求 id, 供应商, 结束时间（北京时间）, 未命中输入, 缓存读, 输出, 状态
    ("m-01", "moonshot",  "2026-12-29 10:02", 10_000, 50_000,   700, "error"),
    ("f-01", "fireworks", "2026-12-29 10:03", 60_000,      0, 1_200, "ok"),
    ("m-02", "moonshot",  "2026-12-29 11:20",  2_000, 60_000,   900, "ok"),
    ("m-03", "moonshot",  "2026-12-30 07:40",  5_000, 40_000,   800, "ok"),
    ("m-04", "moonshot",  "2026-12-30 09:15",  8_000,      0,   300, "ok"),
]
# 上游导出的逐请求用量（时间是 UTC）
THEIRS = [
    ("m-01", "moonshot",  "2026-12-29 02:02", 10_000, 50_000,   716),
    ("f-01", "fireworks", "2026-12-29 02:03", 60_000,      0, 1_200),
    ("m-02", "moonshot",  "2026-12-29 03:20", 62_000,      0,   900),
    ("m-03", "moonshot",  "2026-12-29 23:40",  5_000, 40_000,   800),
    ("m-04", "moonshot",  "2026-12-30 01:15",  8_156,  4_224,   300),
    ("m-99", "moonshot",  "2026-12-30 01:16",  3_000,      0,   200),
]


def usd(vendor, tokens):
    return sum(n * p for n, p in zip(tokens, PRICE[vendor])) / 1e6


def explain(ours, theirs, status):
    if theirs is None:
        return "上游没有这条：可能还没到账，或没收费"
    if ours is None:
        return "自己没有记录：漏记的重试，或密钥在别处被用"
    if ours == theirs:
        return ""
    if status == "error":
        return "失败的尝试：自己的数是估的，以上游为准"
    if sum(ours[:2]) != sum(theirs[:2]):
        return "输入总数不同：用同一请求复测"
    if ours[1] != theirs[1]:
        return "输入总数相同，缓存命中数不同：查缓存计价"
    return "输出数不同：核对流末尾的 usage"


def match_requests():
    ours = {r[0]: r for r in OURS}
    theirs = {r[0]: r for r in THEIRS}
    for rid in sorted(ours.keys() | theirs.keys()):
        a, b = ours.get(rid), theirs.get(rid)
        vendor = (a or b)[1]
        x, y = a and a[3:6], b and b[3:6]
        gap = (usd(vendor, y) if y else 0) - (usd(vendor, x) if x else 0)
        note = explain(x, y, a and a[6])
        print(f"{rid} {vendor:<9} {gap:+.6f}  {note or '一致'}")


def daily(rows, source_tz, report_tz):
    total = defaultdict(float)
    for r in rows:
        when = datetime.strptime(r[2], "%Y-%m-%d %H:%M").replace(tzinfo=source_tz)
        total[when.astimezone(report_tz).strftime("%m-%d")] += usd(r[1], r[3:6])
    return {day: round(v, 6) for day, v in sorted(total.items())}


print("逐请求（上游 − 自己，美元）")
match_requests()
print("按天，两边都按 UTC 切：")
print("  自己", daily(OURS, BEIJING, UTC))
print("  上游", daily(THEIRS, UTC, UTC))
print("按天，自己按北京时间切：")
print("  自己", daily(OURS, BEIJING, BEIJING))
```

```text title="reconcile.py 的输出"
逐请求（上游 − 自己，美元）
f-01 fireworks +0.000000  一致
m-01 moonshot  +0.000160  失败的尝试：自己的数是估的，以上游为准
m-02 moonshot  +0.108000  输入总数相同，缓存命中数不同：查缓存计价
m-03 moonshot  +0.000000  一致
m-04 moonshot  +0.001157  输入总数不同：用同一请求复测
m-99 moonshot  +0.008000  自己没有记录：漏记的重试，或密钥在别处被用
按天，两边都按 UTC 切：
  自己 {'12-29': 0.22, '12-30': 0.019}
  上游 {'12-29': 0.32816, '12-30': 0.028157}
按天，自己按北京时间切：
  自己 {'12-29': 0.194, '12-30': 0.045}
```

逐条解读：

- **m-01** 是断开的那次，自己估 700 个输出 token，上游记 716 个，以上游为准，补记 0.000160 美元。
- **m-02** 的输入总数都是 62,000，上游却没有给缓存折扣，差 0.108 美元，是几条里最大的一笔。只比较输入总数发现不了它。
- **m-04** 的输入多了 4,380 个 token，其中 4,224 个标成缓存命中，和第七章论文里的样子相同。金额只差 0.001 美元，按金额设阈值会漏掉，按 token 数一眼就能看出来。
- **m-99** 自己没有记录，要查是漏记了重试，还是密钥在别处被用了。

按天汇总时，两边都用 UTC，12-29 差 0.108160 美元，正好是 m-01 和 m-02 之和。自己如果按北京时间切天，12-29 会变成 0.194，多出一笔与上游无关的差异。

### 3. 自己接多家，还是用聚合商

两种办法在切换和对账上的差别：

| | 自己接多家 | 用聚合商 |
|---|---|---|
| 切换 | 规则自己定，可以续写、可以先在原端点重试 | OpenRouter 在上游返回响应头之前自动换；之后出错以错误事件结束，由客户端决定下一步 |
| 会话粘性 | 自己维护，能把会话标识直接传给供应商 | 自带，粒度由聚合商决定 |
| 失败的花费 | 上游收了就是自己付 | 中途出错的由聚合商承担（OpenRouter） |
| 对账 | 每家一套数据格式、时区和到账时间 | 只对一份账单，但看到的是聚合商转报的用量 |
| 发现上游多报 | 直接比较官方与各家 | 要先弄清是上游还是聚合商的差异，需要上游请求 id |
| 额外费用 | 自己维护适配代码和账本 | OpenRouter 不加价，但用银行卡充值收 5.5% 手续费 |

Table: 自己接多家与用聚合商在切换和对账上的取舍

可以混着用：流量大的一两个模型直接接供应商，拿到折扣和完整的原始用量；长尾模型和备用路径交给聚合商。无论哪种，账本都要按尝试记录，抽查都要自己做。

## 九、本文小结

- **两种 MaaS**：自己运行模型的供应商控制量化和缓存，聚合商只控制发给谁，看不到上游内部，成本按上游报的 token 数结算。路由的单位是端点，由供应商、量化、区域和服务档位决定。
- **同名不等于相同**：量化、最大输出、支持的参数写在端点记录里，对话模板和工具调用解析要靠测试。校验成绩当门槛用，不当排名用。
- **选端点**：先用硬条件过滤，再比较这一次的实际花费。例子里官方命中 50,000 个缓存 token，花 0.042 美元，比标价只有一半的 Fireworks Spot 还便宜。
- **切换**：客户还没收到模型输出时可以换一家重发；收到之后，只有不带思考、不限定格式的纯文本能续写，还要备用端点真的支持预填。长输入的会话断开后，先在原端点重试一次。
- **用量**：各家字段口径不同，先换成未命中、缓存读、缓存写、输出四项。客户主动断开时，缓存折扣通常会丢掉。
- **对账**：逐请求核 token 数，按天核金额，按月核账单。两边一致只说明上游前后一致，多报要用固定请求抽查。

**落地顺序**：

1. 先建账本：每次尝试一条，保存上游请求 id 和原始 `usage`。后面的切换统计和对账都要用它。
2. 写归一函数和两条检查，用每家的一个真实响应做测试。
3. 整理候选端点表，写明最大输出、支持的参数、校验结果和单价（带时间段）。
4. 打开首 token 之前的切换、熔断和会话粘性。
5. 跑起逐请求和按天的对账，先处理完正常原因造成的差异。
6. 加上固定请求抽查，把结果接回候选端点表。
7. 最后再考虑流中续写：逐个端点验证预填，只对纯文本请求打开。

## 十、自测

1. 一个端点的输入标价是官方的一半，都没有缓存写费用。什么情况下继续用官方反而便宜？

   <details markdown="1"><summary>答案</summary>

   会话的大部分输入能在官方命中缓存时。例子里官方命中 61% 以上的输入，就比 Fireworks Spot 便宜。

   </details>

2. 例子的请求如果输入只有 2,000 token、没有任何缓存，输出仍是 1,200 token，官方和 KT 各花多少？

   <details markdown="1"><summary>答案</summary>

   官方：2,000 × 2.00 + 1,200 × 10.00 = 16,000，除以一百万是 0.0160 美元。KT：2,000 × 0.30 + 1,200 × 8.00 = 10,200，是 0.0102 美元。输出占了大头，所以差距比输入标价的差距小得多。

   </details>

3. 上游返回了 200，流里第一个事件就是错误。聚合层还能换一家重发吗？

   <details markdown="1"><summary>答案</summary>

   看聚合层有没有把 200 转发给客户，以及转发过什么。还没转发，可以换。已经转发了 200 但没有模型输出，技术上仍可以在同一个流里接上另一家的输出；像 OpenRouter 这样的实现则是发一个错误事件后结束，由客户端重发。

   </details>

4. 流的连接关闭了，没有收到 `error`，也没有收到 `finish_reason`。应该当成正常结束吗？

   <details markdown="1"><summary>答案</summary>

   不应该。没有 `finish_reason` 说明输出不完整，要按中断处理。

   </details>

5. 一个请求限定了 JSON 格式，输出到一半断开，备用端点支持预填。为什么仍然不续写？

   <details markdown="1"><summary>答案</summary>

   第二家的约束解码从头跟踪语法，不知道前半段写到了哪一步，拼起来可能不是合法的 JSON。应当丢弃后从头重来。

   </details>

6. Anthropic 返回 `input_tokens` = 3,000、`cache_read_input_tokens` = 20,000、`cache_creation_input_tokens` = 1,000，输入总数是多少？

   <details markdown="1"><summary>答案</summary>

   24,000。Anthropic 的 `input_tokens` 不含缓存读写，三项要相加。

   </details>

7. 用户在例子的请求输出到第 700 个 token 时点了「停止」，为什么 OpenRouter 收 0.127 美元，比让它写完的 0.042 还多？

   <details markdown="1"><summary>答案</summary>

   缓存命中数在流的末尾才报，提前断开就收不到，60,000 个输入 token 全部按未命中的价格算，共 0.120 美元，再加 700 个输出的 0.007 美元。

   </details>

8. LiteLLM 续写成功后，账本里有一条 Fireworks 失败 8 / 14、一条 DeepSeek 成功 108 / 19。DeepSeek 实际报了多少？

   <details markdown="1"><summary>答案</summary>

   100 / 5。成功的那条是两段之和，要减掉失败的那条。

   </details>

9. 逐请求对账时，自己和上游的 token 数全部一致。能说明上游没有多报吗？

   <details markdown="1"><summary>答案</summary>

   不能。自己账本里的数就是上游在响应里报的，一致只说明它前后说法相同。要把同样的请求发给官方端点，比较输入总数。

   </details>

[^q0]: 先过滤，再比较这一次的实际花费。47 个端点里，最大输出不小于 65,536、供应商有公开校验成绩、不是尽力而为档位的有 13 个。例子的上一轮在 Moonshot 官方，50,000 个输入 token 能命中缓存，这一轮花 0.042 美元；换到同样标价的 Fireworks 要 0.132 美元，所以留在官方。有三个端点不用缓存也更便宜，最低的 KT 是 0.0276 美元，但它们都没有公开的校验成绩。如果上一轮的缓存已经失效，结论要重新算。详见[第三章](#三同名模型的差异)和[第四章](#四选一个端点)。
[^q1]: 例子的请求不能。断开时输出的都是思考内容，换一家没有办法接着想，只能从头重来；不带思考、不限定格式的纯文本，在备用端点支持预填时才能续写。钱由谁付看是谁中断的：上游中途出错，OpenRouter 不向客户收 token 费；客户主动断开，要付已送达的输出，输入通常还拿不到缓存折扣，共 0.127 美元。自己直接接供应商时没有人兜底，按上游会收来记账，最多 0.037 美元。详见[第五章](#五失败后切换)和[第六章第 3 节](#3-中断时由谁付)。
[^q2]: 每次尝试记一条，先把各家用量换成同一种记法，再分三级核对：逐请求核 token 数，按天核用量和金额，按月核账单。但两边一致只说明上游前后说法相同，要发现多报，得把一组固定请求同时发给官方和各家，比较输入 token 总数。详见[第七章](#七与上游对账)。
