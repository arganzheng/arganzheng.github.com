---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（02）：找到切入点——从 issue、RFC 到性能回归"
subtitle: "Finding Your Entry Point: Issues, RFCs, Roadmaps, CI Failures and Regressions"
tags: [Open Source, PyTorch, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-15
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0 发布于本文日期之后。

一个很典型的第一次贡献是这样开始的：2026 年 9 月 7 日，打开 PyTorch 的 issue 列表，按 `good first issue` 过滤，看到 #191394 "[Elastic] FileStore rendezvous leaks the mkstemp file descriptor"——`_create_file_store()` 调了 `tempfile.mkstemp()` 却没有关掉返回的文件描述符。问题描述清楚、附了代码链接、改动显然只有几行。花一个晚上搭好环境、复现、修掉、补一个回归测试，第二天开 PR。然后发现，这个 issue 下已经挂着 **16 个 open 的 PR**。你的是第十七个。

![#191394 下修同一处泄漏的 24 个 PR，从开出到关闭](/img/in-post/finding-your-entry-point-in-open-source-pr-pileup.svg)

**说明**：

- issue 在 7 月 29 日早上开出，不到三个小时，第一个 PR #191425 就来了。它带着修复和回归测试，后面的 23 个 PR 修的都是同一处。
- 9 月 3 日 maintainer 批准了 #191425，9 月 18 日合入，次日把剩下的一起关掉，留言是 "Closing since #191394 is now fixed."
- 从第二个 PR 开始，写得再好也没有用。这件事在动手之前花一分钟就能查到。

第二种开始方式是反过来的：不看 issue，直接做自己觉得有用的东西。一个工程师给 vLLM 写了一个新的 KV cache 传输路径，一千多行，测试齐全，性能数据漂亮。PR 开出来两天后收到一句话：这个规模的架构改动需要先有一个 `[RFC]` issue 讨论设计。`docs/contributing/README.md` 的 "Notes for Large Changes" 一节写得很明白，只是他没读到。

第三种更隐蔽。有人看到一处 docstring 里的拼写错误，顺手改了提 PR。vLLM 的 `AGENTS.md` 写着 "No one-off PRs for tiny edits"，并注明违反这一组规则可能被自动封禁；PyTorch 的 PR 必须关联一个 `actionable` 的 issue，或者写出支持它的 maintainer，两样都没有就自动关闭。vLLM 还有一个叫 `closed-as-slop` 的标签，打在被判定为低质量、由 agent 生成的 PR 上，已经有 151 个。

还有一种是选了做不完的：认领一个要 B200 才能验证的性能优化，或者一个 tracker issue 里的整条线，几周后不了了之。

这几种失败的共同点是：**改动本身可能都是对的，错在选题**。选题没有任何技术难度，却决定了后面所有工作的命运。本篇的核心问题是总纲给出的那一个：

> **一个项目每天新增几十个 issue、几十个 PR。maintainer 最希望有人来做的是哪一类工作？[^q0] 你怎么判断自己选的题不会在一周后被关闭？[^q1]**

本文的规则取自 PyTorch v2.16.0 与 vLLM v0.35.0 的源码树；GitHub 上的标签、issue、PR 状态用 `gh` 查询，除另行注明外都是 **2026-12-30** 的结果，日期按北京时间。issue 和 PR 是活的，你读到时其中一些已经关闭或合入。所以正文讲的是怎样查，具体的编号只当例子。

## 一、总览

maintainer 已经把「想要什么」写出来了，选题就是去读它们，再在动手前核对一次没有人在做。本文按这个顺序组织：先读写明的需求，再找没写成任务、但同样需要人做的事；选中之后查重；最后把候选记进贡献日志。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：先读 maintainer 写明的需求，再找没写成任务的工作，动手前查重，最后记进切入点清单
flowchart TB
    W["<b>想提第一个 PR</b><br/>• 只看 issue 还 open，会撞车<br/>• #191394 前后有 24 个 PR 修同一处"]
    subgraph S1["maintainer 写明想要什么（第二、三章）"]
        direction TB
        L["<b>标签（第二章）</b><br/>• PyTorch 的状态机：needs reproduction / research / design / actionable / won't fix<br/>• actionable 是打标的 maintainer 承诺会 review<br/>• 标签怎样打上：路径 → module → oncall<br/>• vLLM：help wanted 与 Job Board"]
        RFC["<b>RFC 与 roadmap（第三章）</b><br/>• 什么时候要 RFC：vLLM 超过 500 行的架构改动<br/>• PyTorch 的 rfcs 仓库，vLLM 的 #91;RFC#93; 模板<br/>• 没打勾的 roadmap 项，也可能已经做完"]
        L -->|"小 issue 看标签，大改动先走 RFC"| RFC
    end
    subgraph S2["没有写成任务、但同样需要人做的（第四到七章）"]
        direction TB
        CI["<b>CI 失败（第四章）</b><br/>• vLLM 的 Dashboard，PyTorch 的 DISABLED issue<br/>• 关闭不等于修好：#195960 又被重开<br/>• 从一个 flaky test 到一个 PR"]
        PF["<b>性能回归（第五章）</b><br/>• 报告五要素：版本对、脚本、硬件、数字、范围<br/>• 带数字的报告本身就是贡献"]
        DC["<b>文档与类型（第六章）</b><br/>• 两个项目都不欢迎单个 typo<br/>• 成体系地做：Adadelta 的示例怎样一次修好"]
        OT["<b>不起眼但有价值的工作（第七章）</b><br/>• 补测试、清理到期的弃用项<br/>• 把 issue 里的复现整理成测试<br/>• 测出「没有差别」也算完成"]
        CI ~~~ PF ~~~ DC ~~~ OT
    end
    D["<b>先讨论再动手，以及查重（第八章）</b><br/>• 先查是不是已经修好，再查有没有人在做<br/>• 认领留言带上核对结果、定位和方案<br/>• vLLM 每人最多 6 个 open PR<br/>• 打分表：这个题一周后会不会被关"]
    LOG["<b>贡献日志：切入点清单（第九章）</b><br/>• 九月的六个候选后来怎样了<br/>• 十二月重新查的六个，各走一遍判断<br/>• 哪些标签下还有空位"]
    W --> S1
    S1 -->|"标签之外还有四类"| S2
    S2 -->|"选中一个，动手前先查重"| D
    D -->|"候选和查询日期记下来"| LOG
    classDef want fill:#fff3e0,stroke:#b45309;
    classDef src fill:#e3f2fd,stroke:#1565c0;
    classDef act fill:#f3e5f5,stroke:#7b1fa2;
    classDef log fill:#e8f5e9,stroke:#2e7d32;
    classDef start fill:#fdecea,stroke:#c62828;
    class W start;
    class L,RFC want;
    class CI,PF,DC,OT src;
    class D act;
    class LOG log;
```

**说明**：

- **标签**：maintainer 表达「想要什么」的主渠道。PyTorch 的 `actionable` 是 review 承诺，vLLM 靠 `help wanted` 加分步骤的正文（[第二章](#二标签maintainer-表达想要什么的主渠道)）。
- **RFC 与 roadmap**：大改动从讨论开始，不从 PR 开始；roadmap 里的一项也可以是切入点（[第三章](#三rfc-与-roadmap大改动从哪里开始)）。
- **CI 失败**：不需要设计讨论，范围被一个测试框住（[第四章](#四ci-失败低风险高感谢度的切入点)）。
- **性能回归**：能复现的回归报告，自己不修也有用（[第五章](#五性能回归带数字的报告本身就是贡献)）。
- **文档与类型**：单个 typo 不受欢迎，要成批、有上下文地做（[第六章](#六文档类型与不欢迎单个-typo)）。
- **不起眼但有价值的工作**：补测试、清理弃用、整理复现、做测量（[第七章](#七不起眼但有价值的工作)）。
- **查重**：issue 没关不等于没修，先查已合入的修复，再查 open 的 PR（[第八章](#八先讨论再动手以及查重)）。
- **切入点清单**：系列贯穿的 `contrib-log.md` 第二页，每一行带查询日期（[第九章](#九贡献日志切入点清单)）。

这些做法背后是同一个理由：AI 辅助让「写出一个看起来能用的 PR」几乎没有成本，**reviewer 的时间成了唯一的瓶颈**。第十七个重复的 PR、没有 RFC 的千行改动、只改一个字母的 PR，都要走完 CI 和 review，收益却很小。两个项目的应对也一样：把什么值得做写得更明确，把没按规则来的 PR 更快地关掉。规则越明确，认真选题就越有依据。

## 二、标签：maintainer 表达"想要什么"的主渠道

### 1. PyTorch：actionable 与 issue 的状态机

v2.16.0 的 `CONTRIBUTING.md` 有一节 "Issue lifecycle"，把 issue 的状态写成了定义。新 issue 先由 bot 分诊，打上 `triaged` 和 `module:` / `oncall:` 标签；再由这个模块的 maintainer 打上下面五个标签之一，或者直接关闭。

| 状态标签 | 含义 | 你能做什么 |
|---|---|---|
| `needs reproduction` | 问题还没有被复现 | 复现它，由 maintainer 确认 |
| `needs research` | 还没决定这个 bug 是不是真的、这个功能要不要 | 提供证据，由 maintainer 决定值不值得做 |
| `needs design` | 要修或要加，但怎么做没有定 | 在 issue 里提出设计，由 maintainer 认可 |
| `actionable` | 信息足够任何人写出一个好 PR，**打标的 maintainer 愿意 review** | 发 PR |
| `won't fix` | 报告成立，但代价大于收益，不会修，也不会 review 它的修复 | 不用做，这是终态 |

Table: PyTorch issue 的五个状态标签

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 216}}}%%
%% 图：PyTorch issue 的状态与外部贡献者在每个状态能做的事
flowchart TB
    NEW["新 issue"] --> TR["<b>triaged</b><br/>bot 打 module: 或 oncall: 标签"]
    TR -->|"模块的 maintainer 判断"| R["<b>needs reproduction</b><br/>你能做：复现，写成最小测试贴在评论里"]
    TR --> S["<b>needs research</b><br/>你能做：提供「bug 是真的 / 功能有价值」的证据"]
    TR --> D["<b>needs design</b><br/>你能做：提出设计，参与讨论"]
    R -->|"maintainer 确认复现"| A
    S -->|"maintainer 决定要做"| A
    D -->|"maintainer 认可设计"| A
    TR --> A["<b>actionable</b><br/>• 信息足够写出好 PR<br/>• 打标的 maintainer 愿意 review"]
    A --> PR["你写 PR，描述里写 Fixes #N"]
    R -.-> NP["<b>won't fix</b><br/>代价大于收益，终态"]
    S -.-> NP
    D -.-> NP
    style A fill:#eefaf0,stroke:#4d9a5c
    style PR fill:#eefaf0,stroke:#4d9a5c
```

**说明**：

- **四种状态不是一条直线**：maintainer 按 issue 的情况直接打其中一个，不必依次走完。
- **没有写权限的人，只有到 `actionable` 才该发 PR**。`CONTRIBUTING.md` 的原话是 "you should never send a PR that doesn't have a corresponding issue with the "actionable" label"；唯一的例外是某位 maintainer 事先同意，并在 PR 模板的 "Supported by" 一行写出他的名字。两样都没有，PR 会被自动关闭。
- **`actionable` 的第二个条件最有用**：不只是「可以做」，而是「有人等着收」。这是判断一个题一周后会不会被关的最强信号。
- **issue 有没有 assignee 也有含义**：有，表示那个人在推进；没有，表示在向社区求助。
- **情况变了可以请求重新评估**：文档写的做法是自己去掉标签并留言，但同一份文档的 "Current status" 注明 bot 还不支持去标签。目前的做法是在 issue 里补上新信息，并提到打标签的那位 maintainer。

> [!NOTE] Java 经验参照：JIRA 的状态流转与 component
>
> `module:` 前缀对应 JIRA 的 component 字段，这五个状态对应一条 workflow。读法也一样：先按 component 过滤到自己熟的那一块，再按状态过滤到「可以动手」的那一档。
>
> 两处对不上。第一，JIRA 的状态流转是强制的，没配置的 transition 走不过去，所以状态是系统事实；GitHub 标签没有这层，有权限的人可以随手加减，`actionable` 是**某一位 maintainer 的承诺**，也可能被默默摘掉。第二，JIRA 里 assignee 就是认领机制，看一眼就知道有没有人在做；PyTorch 的 assignee 由 maintainer 设置，「assignee 为空」完全不等于「没人在做」，要靠第八章的查重。

`actionable` 是被激烈争抢的池子。取最新 60 个 open 的 `actionable` issue 来看，**60 个全都已经有 open PR**。从 issue 开出到第一个 PR 出现，中位数是 11 小时，41 个不超过 24 小时；其中 19 个的第一个 PR 就是提 issue 的人自己写的。所以光看标签不够，还要看第八章的查重。

### 2. PyTorch：另外两类帮你选题的标签

全仓有近八百个标签，大部分按前缀分组，与选题有关的只有两类前缀：

- **`module:`**（约 260 个）：归属到哪个子系统，决定谁来分诊。例如 `module: dynamo`、`module: cuda`、`module: docs`、`module: typing`、`module: tests`。
- **`oncall:`**（18 个）：进哪个 oncall 队列，例如 `oncall: pt2`、`oncall: distributed`。

`ciflow/`、`release notes:`、`topic:` 打在 PR 上，决定跑哪些 CI、怎样归类，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

除了状态标签，还有一组没有统一前缀的标签表示「欢迎程度」，描述引自 `gh label list`：

| 标签 | 描述（原文） | 对贡献者的含义 |
|---|---|---|
| `good first issue` | （无描述） | 特别简单、适合新人的 `actionable` issue；打上它会自动补上 `actionable` |
| `OSS contribution wanted` | PR from open source contributors welcome to solve this issue. | 明确希望外部人来做 |
| `better-engineering` | Relatively self-contained tasks for better engineering contributors | 工程清理类任务，自包含 |
| `agents-banned` | Do not use agents to fix an issue with this label. | **不能用 agent 修** |
| `internal ramp-up task` | Tasks that are suitable for new folks w/ high-touch guidance from senior PyTorch folks | 面向内部新人，外部人做要先问 |
| `high priority` | （无描述） | 回归、硬崩溃、静默错误结果；通常已有人在做 |
| `small` / `large` | We think this is a small issue to fix... / We think that this is a pretty chunky piece of work | 规模估计 |
| `low priority` | We're unlikely to get around to doing this in the near future | maintainer 近期不会做，你做了也可能等很久 review |
| `module: flaky-tests` / `skipped` | Problem is a flaky test in CI / Denotes a (flaky) test currently skipped in CI. | 第四章的入口 |
| `module: regression` | It used to work, and now it doesn't | 第五章的入口 |
| `has workaround` | （无描述） | 紧迫性低 |
| `bot-triaged` | This is a label only to be used by the auto triage bot | 模块标签是 bot 打的，准确度打折 |

Table: PyTorch 表示欢迎程度的标签

各标签下有多少 open 的 issue，用一条命令查：

```bash title="查一个标签下有多少 open 的 issue"
gh api -X GET search/issues -q .total_count \
  -f q='repo:pytorch/pytorch is:issue is:open label:"needs reproduction"'
```

查询时 `actionable` 约 800 个，占 open issue 的 5%；`needs reproduction` 约 560 个；`needs design` 和 `needs research` 各三百多个。

### 3. PyTorch：标签怎样打上，最后谁会看到

标签大多不是人打的。知道它怎样来，就能反过来用：想做某个子系统，先看它的标签对应哪些目录；issue 没人理，先看它落进了哪个队列。

![一个 PR 和一个 issue 各自怎样得到标签，最后谁会看到](/img/in-post/finding-your-entry-point-in-open-source-label-flow.svg)

**说明**：

- **PR 按改动的文件路径打标**，规则在 `.github/labeler.yml`：键是标签，值是一组路径。图里的两个文件都在 `module: dynamo` 和 `ciflow/inductor` 的路径下。谁来 review 是另一份文件的事，GitHub 按 `CODEOWNERS` 里最后一条匹配的路径请求 reviewer。
- **issue 没有文件，靠分诊 bot 读标题和正文**，打上 `module:` 或 `oncall:`，同时留下 `bot-triaged`。
- **`.github/label_to_label.yml` 再由标签推出标签**，只对 issue 生效。`module: dynamo` 推出 `oncall: pt2`，这个 issue 就进了 pt2 的队列。
- **issue 几天没人理，先看它有没有落进任何一个 `oncall:`**。没有的话，很可能是 `module:` 标签打错或缺失，可以在评论里请求重新分诊。

> [!NOTE] 两份配置文件长什么样
>
> `labeler.yml` 节选，`module:` 决定归属，`ciflow/` 决定跑哪组 CI：
>
> ```yaml
> "module: dynamo":
> - torch/_dynamo/**
> - torch/csrc/dynamo/**
> - benchmarks/dynamo/**
> - test/dynamo/**
> ```
>
> `label_to_label.yml` 节选，出现 `any` 里任何一个标签，就加上 `then` 里的标签：
>
> ```yaml
> - any:
>   - "good first issue"
>   then:
>   - "actionable"
> - any:
>   - "module: dynamo"
>   - "module: inductor"
>   - "module: pt2-dispatcher"
>   - "oncall: export"
>   # 省略 4 行
>   then:
>   - "oncall: pt2"
> ```
>
> 推导可以连着走：`module: opcheck` 推出 `module: custom-operators`，再推出 `module: pt2-dispatcher`，最后到 `oncall: pt2`。

### 4. vLLM：没有状态机，看 help wanted 与 Job Board

vLLM 只有 78 个标签，没有状态机，也没有统一的前缀。与选题相关的：

| 标签 | 描述（原文） | 含义 |
|---|---|---|
| `good first issue` | Good for newcomers | 新人任务，Job Board 的第一个链接 |
| `help wanted` | Extra attention is needed | maintainer 希望外部人来做，通常**规模较大、正文里有分步骤说明** |
| `feature request` / `bug` / `RFC` / `performance` / `ci-failure` | New feature or request / Something isn't working /（无描述）/ Performance-related issues / Issue about an unexpected test failure in CI | 由对应的 issue 模板自动打 |
| `stale` / `unstale` / `keep-open` | Over 90 days of inactivity / Recieved activity after being labelled stale / Prevents stale label being applied | 90 天没有活动标 `stale`，再过 30 天关闭；`keep-open` 可以豁免 |
| 领域、硬件、模型标签 | `frontend`、`quantization`、`scheduler` 等；`rocm`、`cpu`、`tpu` 等；`qwen`、`deepseek`、`glm` 等 | 按方向过滤 |
| `closed-as-slop` | Pull request determined to be low effort and agent generated | 打在被关闭的低质量 PR 上 |

Table: vLLM 与选题相关的标签

`good first issue` 只剩 14 个，`help wanted` 23 个；`bug` 接近 900 个。

`docs/contributing/README.md` 的 "Job Board" 一节给出四个链接：

- **Good first issues**，下面有 "Selected onboarding tasks"
- **New model requests**，下面有 "Models with multi-modal capabilities"

两个子项各指向一个 GitHub Project 看板，由 maintainer 维护，是标签之外的入口。但 "New model requests" 链到 `new-model` 标签，而当前带这个标签的 open issue 是 0 个。找新模型的需求要按标题搜：

```bash title="按标题找新模型的需求"
gh issue list --repo vllm-project/vllm --state open --search '"[New Model]:" in:title'
```

这条命令查到 7 个，没有一个带标签。原因写在 vLLM 自己的 `docs/contributing/labels.md` 里：没有规则去打的标签只能靠人打，而 "in practice that means it mostly doesn't get applied at all"。文档里的链接和仓库的现状对不上时，以仓库为准。

### 5. vLLM：标签怎样自动打上

`docs/contributing/labels.md` 写明了三套规则：

| 规则所在的文件 | 对谁生效 | 依据 |
|---|---|---|
| `.github/mergify.yml` | PR | 改动的文件路径或标题 |
| `.github/workflows/issue_autolabel.yml` | issue | 主要看标题里的关键词 |
| `.github/ISSUE_TEMPLATE/*.yml` | issue | 用了哪个模板 |

Table: vLLM 自动打标的三套规则

对选题有两个用处：

- **按硬件或模型过滤 issue 时，记得它是关键词匹配的结果**。`rocm` 会匹配标题里的 `amd`、`aiter`，以及标题或正文里的 `gfx`、`hip-` 和 MI 系列的型号；会有误报，标题里没写这些词的也会漏掉。
- **有些代码的负责人写在 `mergify.yml` 里**，例如改了 `modelopt.py`，会自动指派一位固定的人。

> [!NOTE] mergify 的规则怎样写
>
> `new-model` 标签要求**新增**模型文件，改已有的模型不会打上：
>
> ```yaml
> - name: label-new-model
>   conditions:
>     - label != stale
>     - or:
>       - and:
>         - added-files~=^vllm/model_executor/models/.*\.py$
>         - files=vllm/model_executor/models/registry.py
>       - added-files~=^vllm/models/(?!common/)[^/]+/__init__\.py$
>   actions:
>     label:
>       add:
>         - new-model
> ```
>
> `performance` 则只看路径：改了 `benchmarks/`、`vllm/benchmarks/`、`tests/benchmarks/` 或 `.buildkite/performance-benchmarks/` 就会打上。同一个文件里还有几条不打标签的规则：冲突时加 `needs-rebase` 并通知作者，让待合入的 PR 与 main 相差不超过一天，pre-commit 或 DCO 失败时留言。

### 6. 用标签读一个 issue

PyTorch #194344 "Testing: Add/Extend dtype-converting copy to CPU test"（2026-08-21）的标签可以逐个翻译：

- **`actionable`**：可以发 PR，有 maintainer 愿意 review；
- **`module: correctness (silent)`**：静默错误结果，属于高优先级的那几类问题；
- **`module: testing`**：与 `torch.testing` 模块有关；
- **`module: accelerator`**：与各后端共用的 accelerator API 有关，暗示 maintainer 想要与设备无关的解法；
- **`triaged` + `bot-triaged`**：已经分诊，但模块标签是 bot 打的。

再读评论。8 月 25 日，maintainer @malfet 说 "It would be good to have a generic test for it ... rather than write an MPS-specific test"，接着说 "Will accept a PR that adds a non-MPS specific test to validate for it"。这是 maintainer 把要求写得最清楚的样子：不仅说了要做，还说了怎么做才收。最早那个 MPS 专用的 PR #194396 当天关闭，作者改开了与设备无关的 #194631。

**标签加 maintainer 的最后一条评论**，几分钟就能判断一个 issue 还有没有位置、位置在哪。

## 三、RFC 与 roadmap：大改动从哪里开始

### 1. PyTorch：pytorch/rfcs 仓库与三步流程

PyTorch 的 RFC 在单独的仓库 `github.com/pytorch/rfcs`，每份 RFC 是一个 Markdown 文件。它的 `README.md` 先划了边界：

> Smaller changes, including bug fixes and documentation improvements can be implemented and reviewed via the normal GitHub pull request workflow on the main PyTorch repo.
>
> RFCs are more suitable for design proposals that are too large to discuss on a feature-request issue, like adding a new abstraction, or if a discussion about the tradeoffs involved in a new addition are non-trivial.

不确定该不该写 RFC，可以先在主仓开一个 issue 问。流程分三步：

| 步骤 | 操作 |
|---|---|
| 1. 写 RFC | fork `pytorch/rfcs`<br/>复制 `RFC-0000-template.md` 为 `RFC-00xx-your-feature.md`<br/>可以只放一个公开 Google Doc 的链接 |
| 2. 收集意见 | 以文件名为标题开 PR，先打 `draft` 标签，准备好后换成 `commenting`<br/>在 `pytorch/pytorch` 开一个 issue 链到这个 PR，由分诊转给相关的 core contributor<br/>也可以发到开发者论坛和 Slack，或按 `CODEOWNERS` 找利害相关的人 |
| 3. 实现 | RFC 被接受后合入，实现它的 PR 要链回 RFC |

Table: PyTorch RFC 的三步

模板的九节是 Summary、Motivation、Proposed Implementation、Metrics、Drawbacks、Alternatives、Prior Art、How we teach this、Unresolved questions，最后用 Resolution 记录结论和跟踪它的 issue。

对选题最有用的是 README 里的两条规则：

- **已接受的 RFC 不一定有人实现**。"The author of an RFC is not obligated to implement it."，每份接受的 RFC 都有一个跟踪它的 issue，可以直接去问有没有人在做。这是一个常被忽视的入口。
- **带 `shelved` 标签关闭的 RFC 不要去做**。它表示项目近期既不想评估，也不想实现。

仓库里有 18 份已合入的 RFC，54 个还在讨论。第二章的那套状态机就来自其中的 RFC-0058，2026 年 10 月 1 日合入。

### 2. vLLM：[RFC] issue 模板与 rfc-required

vLLM 的 RFC 就是一个 issue，用 `.github/ISSUE_TEMPLATE/750-RFC.yml` 开，标题前缀是 `[RFC]: `。

| 字段 | 填什么 | 必填 |
|---|---|---|
| Motivation | 为什么要做 | 是 |
| Proposed Change | 打算怎样改 | 是 |
| Feedback Period | 留多久收集意见，"Usually at least one week" | 否 |
| CC List | 想请谁看 | 否 |
| Any Other Things | 其他说明 | 否 |
| Before submitting a new issue | 勾选：已经搜索过相关 issue，也问过文档站右下角的聊天机器人 | 是 |

Table: vLLM RFC 模板的字段

模板开头提示先看以前的 RFC。它们很多：open 的有 283 个，12 月 21 日到 29 日新开了 14 个，主题从「推测解码的草稿模型怎样配置」到「KV cache 按前缀深度淘汰」。写之前先搜一遍自己的主题。

什么时候必须先开 RFC，`docs/contributing/README.md` 的 "Notes for Large Changes" 给了数字：

> Please keep the changes as concise as possible. For major architectural changes (>500 LOC excluding kernel/data/config/test), we would expect a GitHub issue (RFC) discussing the technical design and justification. Otherwise, we will tag it with `rfc-required` and might not go through the PR.

500 行**不算** kernel、数据、配置和测试。`rfc-required` 这个标签在仓库的标签列表里并不存在，所以不要拿「没被打这个标签」当成通过了；规则本身仍然有效。

### 3. roadmap 与 tracker issue

vLLM 用标题带 `[Roadmap]` 的 issue 当路线图，例如 #61024 "vLLM Roadmap Q4 2026" 和 #33702 "PD Disaggregation with `NixlConnector` Roadmap"。PD 指把 prefill 和 decode 放到不同实例上跑。#33702 的正文是一张带复选框的清单，做完的项链到对应的 PR，没打勾的是待做。通常的做法是挑一项，留言认领，再链上 PR。

但**没打勾不等于没人做**，在 #33702 上能看到三种情况：

| 清单上没打勾的项 | 实际状态 |
|---|---|
| More efficient h2d `copy_blocks` operations for HMA groups | 8 月 31 日有人评论认领，他的 #54483 在 10 月 2 日已合入，复选框一直没更新 |
| FP8 kv cache support、nvfp4 kv cache support | 12 月 5 日有人认领，他手上有一台 B200 |
| Documentation improvements | 12 月 27 日有人开了 #78172，并在评论里说接着写示例 |

Table: roadmap 里三个没打勾的项的实际状态

HMA（hybrid memory allocator）是 vLLM 给混合注意力模型分配 KV cache 的机制。三项都只有读评论才知道结论，复选框本身不能当依据。

PyTorch 对应的是标题带 `Tracking:` 或 `[Tracker]` 的 issue，例如 #191236 "Tracking: staged BC rollout — SAC-saved tensors respecting user saved_tensors_hooks"。它带着 `slowroll` 标签，这个标签的描述是 "BC breaking changes that are being slowroll"，即分几步慢慢推进的不兼容改动。这类 issue 往往由 maintainer 自己按节奏推进，先问再动。

另一个入口是 `release-feature-request` 标签，它由同名模板打上，登记每个版本要重点介绍的功能，写明联系人、测试和文档计划。读它能知道 maintainer 最近在忙什么。不要去做这些主线功能本身，可以做它们周边的测试、文档和 benchmark。

### 4. 什么时候需要 RFC

| 改动 | PyTorch | vLLM |
|---|---|---|
| bug fix，几行到几十行 | `actionable` issue → PR | issue（可选）→ PR |
| 新算子 / 新 kernel 变体 | feature-request issue，等 `actionable` | `[Feature]:` issue，新模型用 `[New Model]:` |
| 新抽象、新公开 API、跨模块重构 | `pytorch/rfcs` 的 PR + 主仓 issue | `[RFC]:` issue，意见期通常至少一周 |
| >500 行架构改动 | RFC | RFC |
| 不兼容的改动 | 先在 issue 里讨论，大的走 RFC；PR 模板有 "BC-breaking?" 一栏 | RFC；按 `deprecation_policy.md` 的三个阶段走 |

Table: 什么改动需要 RFC

不要只按行数判断，要看**有没有需要 maintainer 拍板的设计决策**。800 行的纯 kernel 优化不计入那 500 行，可以不走 RFC；200 行但引入了新配置项和新公开接口，就应该先讨论。

## 四、CI 失败：低风险、高感谢度的切入点

### 1. vLLM：Dashboard、failures.md 与 [CI Failure] 模板

vLLM 把 CI 失败的处理流程写在 `docs/contributing/ci/failures.md`。它先回答 PR 作者的问题，「CI 红了，但我觉得不是我弄的」：

> - If your failure **is already listed**, it's likely unrelated to your PR. Help fixing it is always welcome!
> - If your failure **is not listed**, you should **file an issue**.

"Help fixing it is always welcome" 就是对贡献者最直接的邀请。这里说的 "listed" 指 CI Failures Dashboard（GitHub Project 20），上面是 main 上当前已知的失败。已经列出的，也可以在 issue 里补上新的失败链接，或点一个 👍 表示受影响。文档后面几节可以直接照做：

| 环节 | 操作 |
|---|---|
| 报告失败 | 用 `450-ci-failure.yml`<br/>标题格式 `[CI Failure]: failing-test-job - regex/matching/failing:test`<br/>环境字段写 `Still failing on main as of commit abcdef123`<br/>描述里逐条列出 `FAILED failing/test.py:failing_test1` |
| 拿日志 | `.buildkite/scripts/ci-fetch-log.sh --pr <PR>`：拉这个 PR 最新一次构建里所有失败任务的日志，不用登录<br/>`ci-clean-log.sh ci.log`：去掉时间戳和颜色码 |
| 定位 | 在 Buildkite 的 main 分支上二分，找到第一个出问题的构建，写进 issue；找到可疑的 PR 就联系作者 |
| 复现 | `.buildkite/scripts/rerun-test.sh <测试名>`，反复跑同一个测试 |
| 提 PR | 描述里写 `Closes #12345`，加上 `ci-failure` 标签 |

Table: failures.md 的操作手册

模板要求填失败的测试名、是不是 flaky、能不能在本地复现、是不是外部库引起的，以及这个测试的失败历史。

选 vLLM 的 CI 失败时先看两样：

1. **测试名里的路径**，用来判断要什么硬件。`ci-failure` 下只有 9 个 open 的 issue，其中没有 PR 的 5 个里，3 个各需要 MI300 多卡、RTX PRO 6000 和 DGX Spark。能在一块消费级 GPU 上复现的失败，很少留到 issue 里。
2. **最后几条评论**，用来判断它还是不是问题。剩下 2 个已经有人指出早就修好了，第九章会讲到。

### 2. PyTorch：HUD、DISABLED issue 与 skipped 标签

PyTorch 的 CI 状态看板是 HUD（`hud.pytorch.org`）。`CONTRIBUTING.md` 的 "CI failure tips" 说，怀疑失败与自己无关时，先去 HUD 看这个任务在上游是不是已经红了。

它处理 flaky test 比 vLLM 更自动：

1. bot 发现一个测试在 main 上时好时坏，就开一个标题为 `DISABLED test_xxx (__main__.TestClass)` 的 issue，打上 `skipped` 和 `module: flaky-tests`；
2. 约 15 分钟后，CI 在 issue 写明的平台上跳过这个测试；
3. issue 关闭，测试恢复运行；
4. 又发现失败，bot 重新打开同一个 issue。

issue 正文是模板化的，例如 #195960 "DISABLED test_collective_hang"：

> Over the past 6 hours, it has been determined flaky in 4 workflow(s) with 4 failures and 4 successes.
>
> **Debugging instructions (after clicking on the recent samples link):** DO NOT ASSUME THINGS ARE OKAY IF THE CI IS GREEN. We now shield flaky tests from developers so CI will thus be green but it will be harder to parse the logs.

**关闭不等于修好**。#195960 在 9 月 4 日开出，10 月 3 日有人说 "CI is green ... Closing and see if it is still flaky"，10 月 16 日 bot 又抓到一次失败，把它重新打开，到现在还开着。所以看到一个已关闭的 `DISABLED` issue，要看它是被一个修复关掉的，还是只是关掉试试。

被跳过的测试有约 180 个，每一个都是**项目已经承认、暂时没人修**的问题。优点是范围极窄，只有一个测试函数，并且有完整的失败日志；缺点是根因可能很深：竞态、数值精度、硬件差异。它们大多不带 `actionable`（查询时只有 8 个带），按规则，动手写 PR 之前要在 issue 里留言，等 maintainer 回应。

> [!NOTE] 认得就行的几个 CI 模板
>
> - `ci-sev.md`：CI 基础设施出事故时用，标签 `ci: sev`。看到一个开着的 `ci: sev`，说明 main 上的红多半不是你的问题。
> - `disable-ci-jobs.md`：关掉整个 CI 任务，标题是 `DISABLED [WORKFLOW_NAME] / [PLATFORM_NAME] / [JOB_NAME]`，要有写权限。
> - `disable-autorevert.md`：暂停自动回滚，要 maintainer 手工加标签才生效。
>
> 测试框架读取的跳过清单叫 `.pytorch-disabled-tests.json`，对应 `torch/testing/_internal/common_utils.py` 的 `--import-disabled-tests`；`--rerun-disabled-tests` 专门重跑被跳过的测试，用来验证是不是真的修好了。

### 3. 从一个 flaky test 到一个 PR

两个项目的步骤相同，工具不同：

| 步骤 | PyTorch | vLLM |
|---|---|---|
| 找 | `gh issue list --repo pytorch/pytorch --label skipped --state open` | Dashboard<br/>`gh issue list --repo vllm-project/vllm --label ci-failure --state open`<br/>Buildkite 的 "Test Reliability on main"，按可靠性从低到高排 |
| 复现 | 从 issue 里的日志链接找到失败的任务；本地 `python test/xxx.py -k test_name` 多跑几次 | `ci-fetch-log.sh` 拿日志；`rerun-test.sh <测试名>` 循环跑 |
| 定位 | HUD 上按时间找首次失败的 commit；`git bisect` | Buildkite 上这个测试的历史；`git bisect` |
| 提 PR | 描述写 `Fixes #<DISABLED issue>`，issue 关闭后测试恢复运行 | 描述写 `Closes #12345`，加 `ci-failure` 标签 |

Table: 修 flaky test 的四步与工具

修 flaky test 感谢度高，因为它直接减少 maintainer 每天要处理的噪音；风险低，因为不需要设计讨论，改动也被一个测试框住。门槛是耐心：失败率只有几个百分点的测试，可能要跑几十遍才抓到一次。

## 五、性能回归：带数字的报告本身就是贡献

### 1. vLLM：性能 issue 模板与 benchmark 的位置

vLLM 有专门的模板 `700-performance-discussion.yml`，标题前缀 `[Performance]: `，自动打 `performance` 标签。它的字段都不必填，让一个模板同时服务三种用途：提出优化方案、报告性能回归、其他讨论。报告回归时，要求给出能确认回归的对比数据；环境一栏贴 `collect_env.py` 的输出。

跑数据的工具在两个地方：

- **端到端**用 `vllm bench` 的子命令：`latency`、`serve`、`throughput`。`benchmarks/benchmark_serving.py` 这几个旧脚本只剩一段弃用提示，运行就退出。
- **单个 kernel** 用 `benchmarks/kernels/` 下的脚本，例如 `benchmark_fp8_gemm.py`、`benchmark_layernorm.py`。自己新写的 kernel benchmark 也放这里，`tests/AGENTS.md` 写明不要放进 `tests/`。

此外，`benchmarks/` 下还有前缀缓存、优先级调度、长文档问答、结构化输出、多轮对话等专项脚本；CI 的性能基线在 `.buildkite/performance-benchmarks/`。

`performance` 标签下有 70 多个 open 的 issue，两类都是好样本：#55462 "AWQ CUDA GEMM kernel is heavily L1/Memory bound (Profiled on RTX 3070 Ti)" 是带 profile 的分析，在一块消费级显卡上做的（<span class="inline-tip" data-tip="Activation-aware Weight Quantization，按激活大小保护关键权重的低比特量化方法">AWQ</span>，<span class="inline-tip" data-tip="general matrix multiply，通用矩阵乘">GEMM</span>）；#75806 "SM90 (8× H800, TP8) decode regression after #74658: ITL 10.2 → 11.9 ms" 是带版本对和前后数字的回归报告。

### 2. PyTorch：标签、benchmarks/ 与发布前的窗口

PyTorch 没有性能 issue 模板，用通用的 `bug-report.yml`，涉及 `torch.compile` 时用 `pt2-bug-report.yml`，靠标签区分：`module: performance` 和 `module: regression`，后者有约 200 个 open。

`benchmarks/` 下有 22 个子目录，按子系统组织。常用的：

| 子目录 | 测什么 |
|---|---|
| `operator_benchmark/` | 单个算子 |
| `dynamo/` | `torch.compile` 在 TorchBench、HF、TIMM 模型上的表现 |
| `inductor_backends/` | Inductor 的后端 |
| `distributed/` | 分布式 |
| `transformer/`、`gpt_fast/` | Transformer 模型 |
| `instruction_counts/` | 指令数，用来看框架开销 |

Table: PyTorch benchmarks/ 里常用的子目录

`benchmarks/README.md` 只给其中九个附了文档链接，其余要进子目录看。

回归修复还有一个时间上的好处。发布分支切出之后不再收新功能，但**回归修复可以被挑进去**，两个项目都把它列为第一类。所以在切分支之后、发布之前修好一个回归，进版本的机会比同样大小的新功能高得多。具体条件和命令见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)的发布一章。

### 3. 回归报告的五个要素

缺一样，maintainer 就得回来问：

1. **版本对**：好的版本和坏的版本，写 tag 或 commit，不是「最近变慢了」。
2. **复现脚本**：能独立运行。vLLM 优先用 `vllm bench`，PyTorch 优先用 `benchmarks/` 下已有的套件。
3. **硬件和环境**：GPU 型号、驱动、CUDA 或 ROCm 版本，以及**怎样安装的**。
4. **数字**：同一台机器、同一个脚本的前后对比，多跑几次取中位数。
5. **范围**：只在某个形状、dtype、并发下出现，还是普遍如此。

vLLM #63705 "MiniMax-M2.7 throughput regression on TP4+EP in vLLM 0.29 0.31 0.32" 是一个很好的例子。报告者在 4 张 H100 上测了八个版本，附了启动命令和压测命令，下面是其中三个：

| 版本 | 输出吞吐（token/s） | 平均 TPOT（ms） |
|---|---:|---:|
| v0.25.1 | 500.56 | 14.74 |
| v0.26.0 | 522.73 | 14.71 |
| v0.29.0 | 429.29 | 18.05 |

Table: #63705 报告的回归（节选三个版本，2026-10-26）

版本对、脚本、硬件、数字都有，范围也收得很窄：v0.26.0 还好，v0.29.0 变差。吞吐下降 `1 − 429.29 / 522.73 ≈ 18%`。所以别人能马上接着做：有人从两个版本之间改过的默认值里挑出两个嫌疑，再用自己的 4 张 H100 重测。结果 **v0.29.0 反而快了约 8%**（591 → 641 token/s），回归没有复现。两边剩下的差别是安装方式和 `--max-model-len`：报告者用官方 Docker 镜像，复测者用 pip。

这件事说明了两点：

- **五样写全，别人才能反驳或者接手**。复测没有复现也是有用的结果，它把问题缩小到环境的差别上。
- **安装方式也要写**。镜像里带的 FlashInfer、cuDNN 等库的版本，可能和 pip 安装的不同。

还有时间的话，可以再 bisect 出引入回归的 PR，在报告里联系作者。这时修复往往由原作者完成，你的贡献是报告本身。

> [!NOTE] Java 经验参照：JMH 的纪律与这里的差别
>
> 写过 JMH 的话，这五样里有三样是老规矩：固定版本对、固定脚本、多次取中位数。`@Warmup`、`@Measurement`、`@Fork` 防的就是「跑一次就报数」，这套纪律直接能用。
>
> 对不上的是变量和可复现性。JMH 要控制的主要是 JIT 预热、GC 和死代码消除，都在进程里；这里要控制的是 GPU 型号、驱动、CUDA 版本、形状、dtype 和并发，一份没写清卡型号的数字等于没有数字。另外，JMH 的结论别人在自己机器上就能重跑，而 reviewer 很可能没有你这块卡，数字的可信度只能来自方法和命令写全。

## 六、文档、类型与"不欢迎单个 typo"

### 1. 两个项目的原文

vLLM `AGENTS.md` 的 "Contribution Policy (Mandatory)"：

> **No busywork.** No one-off PRs for tiny edits (a single typo, style change, or mutable default); bundle mechanical cleanups with substantive work.

`docs/contributing/README.md` 的 "AI Assisted Contributions" 说的是同一件事：把机械的清理合并成 "a clear, systematic scope"。

PyTorch 没有直接写「不要 typo PR」，但规则加起来效果一样。每个 PR 都要关联 `actionable` 的 issue 或写出支持它的 maintainer，文档改动没有例外；`CONTRIBUTING.md` 还写着：

> **You are personally responsible for what you send**: If the comments, issues or PRs you send are low quality or consistently overly verbose compared to what is expected, your contributions will not be accepted anymore.

`AI_POLICY.md` 划了底线："We do not accept contributions created by fully autonomous agents"，看起来没有人认真参与的 PR 也可能被关闭。只改一个字母的 PR，很难证明有人认真参与过。

### 2. 成体系地做

文档与类型缺口仍然是门槛最低的切入点之一，条件是做成一个有范围、有依据的批次：

| 形态 | 从哪里找 | 例子 |
|---|---|---|
| 一个模块的 docstring 与实际行为对齐 | `module: docs`，看同一模块有没有多个 issue | 所有 optimizer 共用的示例（下一节） |
| 一个子包的类型标注补全 | PyTorch 的 `module: typing` 和 pyrefly；vLLM 的 `pre-commit run mypy --all-files` | 某个子模块里的同一类错误 |
| 一类失效链接或过时引用 | 文档构建的 warning，或用 `rg` 搜旧名字 | 指向已删除模块的条目 |
| 一批到期的弃用项 | 第七章的弃用政策 | 过了移除版本还在的参数 |

Table: 成体系做文档与类型缺口的几种形态

关键是 PR 描述里能说出「**这是什么范围、为什么是这个范围、怎样找全的**」。找全的方法就是[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)讲的 `rg`：

```bash title="用 rg 找全一批同类缺口"
# 在 pytorch 检出根目录：optimizer 的文档里，哪些示例写死了 SGD
rg -n "torch\.optim\.SGD\(" torch/optim

# 在 vllm 检出根目录：哪些弃用项写明了移除版本
rg -n "removed in v0\.[0-9]+" vllm -g '*.py'
```

第一条在 v2.16.0 上命中 5 处：4 处在 `lr_scheduler.py`，1 处在 `sgd.py`。逐个看过就知道都是合理的：学习率调度器总要配一个 optimizer，SGD 自己的文档当然用 SGD。`rg` 给的是候选，要不要改还得读。第二条的结果留到第七章。

### 3. 一个真实例子：Adadelta 的示例

PyTorch #183036 "Adadelta uses SGD in its examples"（2026-05-09，`actionable`、`module: docs`）看起来是 typo，其实不是。报告者发现 `torch.optim.Adadelta` 的文档页里，示例写的是 `torch.optim.SGD(...)`，建议换成 `Adadelta`。maintainer @janeyx99 的回复是：

> I'd review a proper fix for this that doesn't cause the same issue for all other optimizers

为什么会牵涉所有其他 optimizer？那段示例写在基类 `Optimizer` 的 `load_state_dict` 的 docstring 里，所有 optimizer 的文档页都继承它。把 `SGD` 换成 `Adadelta`，Adadelta 的页面对了，Adam、RMSprop 的页面又错了。真正的修法是不写任何一个具体的 optimizer，PR #185401 就是这样改的：

```diff title="PR #185401 对 torch/optim/optimizer.py 的改动（节选）"
-            >>> model = torch.nn.Linear(10, 10)
-            >>> optim = torch.optim.SGD(model.parameters(), lr=3e-4)
+            >>> optimizer = ...  # initialized optimizer matching the saved state
             >>> scheduler1 = torch.optim.lr_scheduler.LinearLR(
-            ...     optim,
+            ...     optimizer,
```

改了一处，所有 optimizer 的页面一起好了。这就是「成体系」：**改内容的来源，不改其中一处的结果**。

这个 issue 还有另一半教训。#185401 在 5 月 30 日就合入了，而 maintainer 上面那句话写在 8 月 11 日，那时修复已经合入两个多月。9 月 2 日有人在评论里指出来，9 月 30 日又有人提醒一次，issue 当天关闭。中间四个月，它一直是一个 `actionable`、没有 open PR、maintainer 说欢迎的 issue，看起来是完美的空位。第八章的查重从这里开始。

## 七、不起眼但有价值的工作

### 1. 补测试

PyTorch 有一类标题以 `[test]` 开头的 issue，例如 #174177 "[test] Add error_inputs for nn.Linear module"。它要给 `nn.Linear` 补「错误输入」的测试：形状不对时，应该抛出哪一种异常、写什么信息。没有新功能，也没有性能数字，但能防止以后有人不小心改坏报错。这类工作散在 `module: tests` 和 `better-engineering` 两个标签下。

动手前仍要读 maintainer 的话。#174177 里 @malfet 说，已有几十个测试在验证这件事，"If one adds that functionality they need to disable existing tests"；给 `nn.Conv2d` 补同样测试的 #174183 里，@albanD 要求所有 `ConvNd` 共用一个函数。这两句就是 PR 收不收的条件，只照 issue 正文做会漏掉。

vLLM 的 `tests/AGENTS.md` 本身就是选题指南：先想清楚防的是什么失败、最便宜的复现层级在哪，再写测试。#39428 "[torch.compile] E2E correctness testing for fusions" 是 maintainer 明确开出来的测试任务：现有的 `tests/compile/fusions_e2e` 只防融合失效，不验证融合后的数值对不对。

### 2. 弃用：vLLM 的三个阶段

vLLM 的 `docs/contributing/deprecation_policy.md` 规定，去掉一个功能要跨几个 minor 版本：

| 阶段 | 状态 | 操作 | 文档里的例子 |
|---|---|---|---|
| 1 | 弃用，默认仍开启 | 标记弃用，警告里写明移除的版本<br/>在帮助文本、日志、API 响应、文档、release notes 里同步<br/>Python API 用 `@typing_extensions.deprecated` | `v0.9.0` |
| 2 | 弃用，默认关闭 | 使用就报错<br/>可以用参数或环境变量重新打开 | `v0.10.0` |
| 3 | 移除 | 从代码里删掉 | `v0.11.0` |

Table: vLLM 弃用的三个阶段

另有两条规矩：补丁版本里不移除功能；政策出台之前就弃用的功能，宽限期从政策生效时算起。

每一步都是一个小而明确的 PR。第一步和第三步几乎是机械的，第二步要判断影响哪些用户。用上一章的 `rg` 在 v0.35.0 上搜，能看到写明移除版本的弃用项，其中有一条已经过期：

```python title="vllm/engine/arg_utils.py（v0.35.0）"
_IR_OP_PRIORITY_DEPRECATION_MESSAGE = (
    "ir_op_priority (--ir-op-priority) is deprecated because vLLM IR is being "
    "removed. It will be removed in v0.34.0."
)
```

写着 v0.34.0 移除，v0.35.0 里还在。这是一个现成的清理任务，但也已经有人在做了，第九章会查到。

PyTorch 把弃用当成兼容性问题，用 `deprecation.yml` 模板给每个弃用的 API 开一个 issue，统一挂在 #201298 下面，写明类型和警告期。

### 3. 把 issue 里的复现整理成测试

`needs reproduction` 下有 560 多个 issue，这个标签的描述就是 "Someone else needs to confirm the repro."。**复现，并写成一个最小的测试**，不需要任何权限，也很少撞车。你推动它走向 `actionable`，就是给下一个写 PR 的人提供了足够的信息。

具体分四步：

1. 把复现脚本精简到能独立运行，越短越好；
2. 在最新的 nightly 上确认仍能复现，写明 commit；
3. 如果能定位到文件和函数，写出来；
4. 用 `TestCase` 的风格写成测试草稿，贴在评论里。

第一步常常就是卡住的地方。#208001 报告 `copy.deepcopy` 一个编译过的模型会丢掉 `dynamic` 等设置，maintainer 照原文运行，脚本里用到的 `_dynamo_ctx` 不存在，只好打上 `needs reproduction`，请报告者给一份能独立运行的。五天后，另一位贡献者给出了一份：同样两种输入大小，原模型编译 1 次，拷贝编译 2 次。问题从「属性好像不对」变成了一个可以数出来的结果。

vLLM 没有 `needs reproduction` 标签，但 `bug` 下大量 issue 停在「报告者环境特殊、没人复现」，同样的工作同样有价值。

### 4. 测量本身就是贡献

vLLM #50128 "[Performance] Measure Transformers backend startup time vs native"（`help wanted`）是把这件事写成任务的范本。它的正文说：

> This comes from an old comment and was never backed by measurements, so the first task is to establish whether the effect is real at all. It may not be.
> ...
> If there is no meaningful difference, say so and close this issue.

**测出来没差别，也算完成**。后来的过程：

1. 8 月 17 日和 18 日，两位贡献者先后贴出测量结果，一位用 L20，另一位用 4 GB 显存的 RTX 3050 笔记本。差别是真的，并且定位到两处：`RMSNormFuser.fuse()` 和编译缓存。
2. maintainer 感谢两人，自己修了比较棘手的第一处，#52766 在两天后合入。
3. 第二处由其中一位贡献者接手。他的第一个 PR 没有合入，换了做法的 #58918 在 10 月 14 日合入。
4. 10 月 24 日，maintainer 认为差距基本消除，关闭了 issue。

一块 4 GB 的笔记本显卡，完成了一个 `help wanted` issue 的第一步。

这一类工作的产出不是 diff，而是**信息**：一个确认的复现、一组数字、一次 bisect 的结果、一份「哪些部分还没人做」的盘点。它们不会出现在 release note 里，却正是 maintainer 缺的，也几乎不会撞车。

## 八、先讨论再动手，以及查重

选中一个题之后，动手之前按固定的顺序查：先看它是不是已经修好了，再看有没有人在做，然后确认自己有没有得到动手的信号。

### 1. 先查是不是已经修好

issue 没关不等于没修：修复它的 PR 可能没有链到这个 issue。#183036 就这样空开了四个月。所以第一步是查已经合入的 PR：

```bash title="查已经合入的修复：PyTorch 看 Merged 标签，vLLM 看 merged 状态"
gh pr list --repo pytorch/pytorch --state closed --search "label:Merged <关键词>"
gh pr list --repo vllm-project/vllm --state merged --search "<关键词>"
```

两条命令不同，是因为 PyTorch 的 PR 由 bot 合入，GitHub 上显示的是 Closed，另外打一个 `Merged` 标签。关键词用出问题的函数名或文件名，不用 issue 标题。

再打开 main 上对应的源码看一眼，确认有问题的那几行还在。已经修好的话，在 issue 里留一条评论，写明是哪个 PR 修的，请 maintainer 关闭。

### 2. 再查有没有人在做

vLLM 把查重写成了可以直接复制的命令，在 `docs/contributing/agent-workflow.md` 的 "Pull Requests" 一节：

```bash title="vLLM 的三条查重命令"
gh issue view <issue_number> --repo vllm-project/vllm --comments
gh pr list --repo vllm-project/vllm --state open --search "<issue_number> in:body"
gh pr list --repo vllm-project/vllm --state open --search "<short area keywords>"
```

三条命令分别查三样东西：

1. 评论里有没有人说「在做」或「已开 #xxx」；
2. 有没有 PR 在正文里引用了这个 issue 号；
3. 有没有 PR 提到了同一块代码。关键词要短，例如 `flashinfer_utils`、`mkstemp`、`_create_file_store`。

第三条最容易省掉，但只有它能抓到**没有链 issue 的重复 PR**：修 #191394 的 24 个 PR 里，#196502 和 #196601 就没有链到 issue。把 `--repo` 换成 `pytorch/pytorch`，同样的命令也能用在 PyTorch 上。

查到了怎么办，`AGENTS.md` 有两条规则：

> **No duplicates.** Before proposing a PR, check open issues and PRs for the same work. If your approach is materially different, explain why in the issue.
>
> **Fail closed.** If the work is duplicate or busywork, do not proceed; explain what is missing.

用 AI 辅助写的 PR，描述里还必须说明它为什么不重复。

### 3. 什么时候可以动手

| 规则 | PyTorch | vLLM |
|---|---|---|
| 动手的信号 | issue 带 `actionable`，或某位 maintainer 事先同意 | `help wanted`、maintainer 回一句 "Sure"，或把你设为 assignee |
| 在 PR 里怎样写明 | "Linked issue or supporting maintainer" 一栏三选一：<br/>`Fixes #`<br/>`Part of #`<br/>`Supported by @` | 描述里写 `Closes #` |
| 没有信号就发 PR | 自动关闭（有写权限的人除外） | 大的架构改动没有 RFC，可能不看 |
| 同时能开几个 PR | 没有写明上限 | 没有写权限的人最多 **6 个**，超过要请 committer 放行 |
| 认领机制 | 无；assignee 由 maintainer 设置，空着表示在向社区求助 | 无；maintainer 可能设 assignee |
| 对 agent 的限制 | 带 `agents-banned` 的 issue 不能用 agent 修；不接受全自动 agent 的贡献 | 不允许纯 agent 的 PR，提交者要能逐行解释 |

Table: 两个项目什么时候可以动手

对于**新功能**，PyTorch 还规定了 issue 怎样写：

> Create a short and to the point issue about the problem you're encountering. You should NEVER include AI-generated explanation of how to solve the problem

也就是说，先开一个只讲问题的短 issue，等 maintainer 标成 `actionable`，再动手。解法留到确定要做之后再谈。

`agents-banned` 目前只有 4 个 open 的 issue，但用 agent 辅助的人每次都要先看一眼标签。

### 4. 认领留言：怎么写、怎么不写

两个项目都没有正式的认领机制，但一条评论仍然有用，前提是它**携带信息**。下面两条留言出自同一时期的 vLLM issue 区。第一条在多个 issue 下重复出现，只换了标题：

```text title="多个 issue 下重复出现的认领模板"
I'd like to take this one (`<issue title 截断>`). I'll dig into the root cause and follow up with a PR shortly. (claiming via @xxx)
```

第二条在 #31414 下，来自另一位贡献者：

> I took a look through the current usages of both modules. `vllm.utils.flashinfer` appears to serve as the general FlashInfer compatibility/wrapper layer, while `vllm.model_executor.layers.quantization.utils.flashinfer_utils` currently contains mostly MoE-specific helpers, including activation mapping, weight layout conversion, padding, and preprocessing.

第二条证明他读了代码，说清了两个模块各管什么，方案也就呼之欲出。第一条没有带来任何信息。用模板的那个账号后来也在 #31414 下留言退出："Stepping back on this one — @lvnpz got here first with the more detailed analysis, and there are already several PRs in flight"。

一条好的认领留言包含：

1. 核对过的结果：已有的 PR 是 #a、#b，或者没有找到相关 PR；
2. 问题在 `<文件>::<函数>`，原因是什么；
3. 打算怎样改，两三句；与 #a 的区别；
4. 预计多大规模，需要什么硬件；
5. 一个明确的问题：这个方向可以吗？需要先开 RFC 吗？

然后**等**。等待期间可以做第七章的事：复现、测量、写测试草稿。这些不会撞车。

### 5. 打分表：一周后会不会被关

动手前按下面的信号逐项核对：

| 信号 | 加分 | 减分 |
|---|---|---|
| 标签 | PyTorch：`actionable`、`good first issue`、`OSS contribution wanted`<br/>vLLM：`help wanted`、`good first issue` | PyTorch：`needs research`、`needs design`、`low priority`、`internal ramp-up task`<br/>vLLM：`stale` |
| maintainer 最后一条评论 | "I'd review a proper fix for this ..."<br/>"Sure"<br/>给出了具体要求 | "we should discuss"<br/>指向一个 RFC<br/>三个月前 |
| 是否已经修好 | main 上问题还在 | 有已合入的 PR 改过同一处 |
| open PR 数 | 0 | 1 个以上且最近有更新<br/>3 个以上，无论状态 |
| 规模 | 几行到一两百行，落在一两个文件 | 超过 500 行没有 RFC<br/>跨多个 `module:` |
| 硬件 | 你手上的卡能复现 | 需要 B200、多机或特定厂商的卡 |
| 与主线的关系 | tracker 或 roadmap 里还没人认领的一项<br/>发布分支上的回归 | 与 `release-feature-request` 正在推进的主线冲突 |
| 项目政策 | 成体系的文档或类型批次<br/>补测试<br/>弃用的一步 | 单个 typo<br/>孤立的风格清理<br/>纯 AI 生成 |

Table: 一周后会不会被关的打分表

减分项里有几个是**硬**的：已经修好、`needs research`、已有 3 个以上 PR、超过 500 行没有 RFC、单个 typo。踩中一个就该换题。加分项里最强的组合是 **`actionable` 加上 maintainer 写明了要什么**：这时你的 PR 是在交付一件已经被要求的东西。

整条判断链如下，每个分叉对应本章的一条规则：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 290}}}%%
%% 图：动手写 PR 之前的判断链：是否已修好、查重、硬性减分项、是否先讨论
flowchart TB
    C["<b>一个候选 issue</b><br/>先查已合入的修复，再跑三条查重命令"] --> DONE{"已经修好？"}
    DONE -->|"是"| STOP0["<b>不用做</b><br/>留言指出修复 PR，请 maintainer 关闭 issue"]
    DONE -->|"否"| DUP{"已有 open PR？"}
    DUP -->|"有，做法相同"| STOP1["<b>不开新 PR</b><br/>可以去 review / 测试已有的那个"]
    DUP -->|"有，做法实质不同"| EXP["在 issue 里说明区别，等回应"]
    DUP -->|"没有"| HARD{"踩中硬性减分项？"}
    HARD -->|"needs research / typo"| STOP2["<b>换题</b>，或先补证据、攒成批次"]
    HARD -->|">500 行无 RFC"| RFC["<b>先开 RFC</b><br/>• PyTorch：pytorch/rfcs<br/>• vLLM：#91;RFC#93; issue"]
    HARD -->|"都没有"| GATE{"有动手信号？"}
    GATE -->|"没有"| CLAIM["<b>写一条带信息的认领留言，然后等</b><br/>等待期间：复现、测量、写测试草稿"]
    CLAIM --> GATE
    EXP --> GATE
    GATE -->|"有"| GO["<b>动手写 PR</b><br/>• PyTorch 的信号：actionable，或 maintainer 事先同意<br/>• vLLM 的信号：help wanted 或 maintainer 一句 Sure"]
    style GO fill:#eefaf0,stroke:#4d9a5c
```

### 6. 每条信号能用多久

这些信号的有效期差别很大，有的几个月不变，有的当天就作废：

| 信号 | 在哪看 | 有效多久 | 过期的样子 |
|---|---|---|---|
| open PR 数、「没人在做」 | 三条查重命令 | 当天 | 一天内就来了第一个 PR；[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)里 vLLM PR 的「不重复」声明，几天后就不成立了 |
| CI 看板上的一条失败 | vLLM 的 Dashboard、PyTorch 的 HUD | 当天到几天 | 别人修了；或 `DISABLED` issue 关掉又重开 |
| maintainer 最后一条评论 | issue 页 | 几周 | 三个月前的一句「欢迎 PR」已经是减分项 |
| RFC 的意见期 | `750-RFC.yml` 的字段 | 通常至少一周 | 没过就动手，等于跳过了讨论 |
| roadmap 里没打勾的一项 | roadmap、tracker issue | 一个发布周期 | 已经合入但没人去打勾 |
| `stale` 的倒计时 | vLLM 的 `stale` 标签 | 90 天，再 30 天 | 自动关闭；有新活动会摘掉 |
| `actionable`、`help wanted` | issue 标签 | 几个月 | 被摘掉，或退回 `needs design` |
| 「不欢迎什么」的政策 | `AGENTS.md`、`AI_POLICY.md` | 按版本 | 增加新的限制，例如 6 个 open PR 的上限 |

Table: 选题信号按有效期排

**说明**：

- **加分项大多是长效的，减分项大多当天就会变**。所以挑题可以慢慢来，**查重要留到临动手前再做**。
- **查重结论最容易过期**。一个 PR 从动手到推上去往往不止几天，每次推送之前都要重查一次。
- **贡献日志的每一行都要带查询日期**。没有日期，一周后自己也分不清哪几行还算数。

## 九、贡献日志：切入点清单

### 1. 模板

本篇给贡献日志新增一页「切入点清单」，沿用总纲的四栏，加上依据：

```markdown title="切入点清单模板"
## 切入点清单（查询日期：YYYY-MM-DD）

| # | 项目 | issue | 来源 | 是否已修好 / 已有人在做 | 预计规模 | 需先讨论? | 结论 | 后来怎样 |
|---|---|---|---|---|---|---|---|---|
| 1 | | #     标题 | 标签 / RFC / CI / 回归 / 缺口 | 已合入的 PR；open PR 数与编号；最后一条评论的日期与作者 | 行数 / 文件数 / 硬件 | 是（为什么）/ 否 | 选定 / 备选 / 放弃（原因） | 日期 + 结局 |

查重命令记录：
    gh pr list --repo <owner/repo> --state closed --search "label:Merged <keywords>"   # vLLM 用 --state merged
    gh issue view <n> --repo <owner/repo> --comments
    gh pr list --repo <owner/repo> --state open --search "<n> in:body"
    gh pr list --repo <owner/repo> --state open --search "<keywords>"

选定：#___。理由：___。下一步：___（留言 / 复现 / 开 RFC / 直接 PR）。
```

「已有人在做」一栏要写**具体的 PR 编号和最后活动日期**，不能写「好像没人」。「结论」可以写「放弃」，六个候选放弃五个是正常的。「后来怎样」过一两个月回填，用来检验自己当时的判断。

### 2. 九月的六个候选，后来怎样了

下面这份清单查于 2026 年 9 月 7 日：从 `actionable`、`good first issue`、`help wanted`、`ci-failure` 四个标签里取候选，逐个跑查重命令。最后一列是 12 月 30 日的状态。

| # | issue | 9 月 7 日的情况 | 当时的结论 | 后来怎样 |
|---|---|---|---|---|
| P1 | PyTorch #183036<br/>Adadelta 的示例用了 SGD | `actionable`、`module: docs`<br/>没有 open PR，但 #185401 已在 5 月 30 日合入 | **放弃**：已经修好，可以留言请 maintainer 关闭 | 9 月 30 日有人留言提醒，当天关闭 |
| P2 | PyTorch #194344<br/>dtype 转换拷贝的测试 | `actionable`<br/>#194631 已按 maintainer 的要求改成与设备无关 | **放弃**：可以去 review 它 | issue 在 12 月 29 日关闭；#194631 还开着，没有 review 结论 |
| P3 | PyTorch #191394<br/>FileStore 泄漏文件描述符 | `good first issue`<br/>16 个 open PR，最早的是 #191425 | **放弃**：缺的不是第十七个 PR | 第一个 PR #191425 在 9 月 18 日合入，其余次日关闭 |
| V1 | vLLM #50128<br/>测 Transformers 后端的启动时间 | `help wanted`<br/>测量已完成；#52766 已合入，#53295 还开着 | **备选**：等后续 | 10 月 24 日关闭；#53295 没合入，同一作者换了做法的 #58918 合入 |
| V2 | vLLM #40544<br/>接入 FlashInfer 的一种融合算子 | `help wanted`<br/>没有 open PR；maintainer 说过 TRTLLM 可能走另一条路 | **备选**：要多卡，先问方向还要不要 | 11 月有人开了 #64957，一直没等到触发 CI 的 `ready` 标签，自己关掉了；issue 已标 `stale` |
| V3 | vLLM #31414<br/>合并两个 flashinfer 工具模块 | `good first issue`、`help wanted`<br/>6 个 open PR，切分方式各不相同 | **放弃**：maintainer 还没决定要哪种 | 10 月 15 日关闭，六个 PR 无一合入 |

Table: 2026 年 9 月的六个候选与它们的结局

**说明**：

- **四个「放弃」都没有判断错**。P3 和 V3 最能说明「有很多 PR」意味着什么：P3 合入的是最早的那一个，V3 是一个都没有合入。后来的人在两种情况下都白做。
- **P1 说明先查已合入的修复值多少**：一条评论就能关掉它，但它空开了四个月。
- **V2 说明「没有 open PR」不等于「有空位」**。方向没有人确认，写出来的 PR 就没有人推动。先问一句，成本要低得多。

当时还有三个备选：#175211（用功能查询代替 `get_device_capability()`）在 12 月 11 日关闭，因为 #200185 已经实现了同样的功能；#189666（`kernelHistogram1D` 的非法访存）的修复 #189685 在 9 月 30 日合入；vLLM #39428（融合的端到端正确性测试）还开着，已标 `stale`，其中 #43610、#54531 两个 PR 仍在等 review。

### 3. 十二月重新查的六个

12 月 30 日换一种取法：不从 `good first issue` 开始，而是从第四到第七章的来源各取一两个，再按第八章的判断链走一遍。

| # | issue | 来源 | 查到什么 | 结论 |
|---|---|---|---|---|
| D1 | PyTorch #211314<br/>`DISABLED test_freevars` | CI 失败<br/>`skipped`、`needs reproduction` | 没有关联的 PR；60 个 workflow 里失败 120 次、成功 60 次；Linux，不需要 GPU<br/>issue 开出后，main 上又有三个相关的改动 | **选定**：先复现，不直接发 PR |
| D2 | PyTorch #174177、#174183<br/>给 `nn.Linear`、`nn.Conv2d` 补错误输入测试 | 补测试<br/>`actionable` | 前者先后有 4 个 PR，后者有 7 个；仍 open 的是 #199307、#196141、#201341<br/>v2.16.0 里 114 个 `ModuleInfo` 只有 23 个写了错误输入，这两个都没有 | **放弃**开新 PR；可以按两位 maintainer 的条件 review 现有的 |
| D3 | PyTorch #208001<br/>`deepcopy` 丢掉编译设置 | 复现<br/>`needs reproduction` | 已有人给出独立复现，并在 12 月 30 日说补丁已备好，问能否发 PR | **放弃**：他先做了，做法正确 |
| D4 | vLLM #43350、#43345<br/>`assert output_size is not None` | CI 失败<br/>`ci-failure`、`stale` | #43261 在 5 月已经修好，8 月也有人留言说明；v0.35.0 的 `cutlass.py` 会在 `__init__` 里设置这个值 | **不写代码**：附上核对结果，请 maintainer 关闭 |
| D5 | vLLM #63705<br/>MiniMax-M2.7 吞吐回归 | 性能回归<br/>`performance` | 报告齐全，但复测没有复现；剩下没测的变量是 Docker 镜像与 pip 安装的差别 | **放弃**：要 4 张 H100 |
| D6 | vLLM `--ir-op-priority`<br/>过了移除版本还在 | 弃用清理<br/>用 `rg` 找到 | #69372 自 11 月 23 日 open，等 review；另一个到期的环境变量也有了 #78100 | **放弃**：已有人在做 |

Table: 2026 年 12 月 30 日重新查的六个候选

**说明**：

- **D1 是唯一要动手的，而且第一步不是写代码**。它的状态是 `needs reproduction`，还没有到可以发 PR 的一档。
- **D4 不需要写代码，但有用**。两个 issue 都在倒计时，留一条带证据的评论，maintainer 就能放心关闭。
- **D6 说明用 `rg` 找到的也要查重**。没有写成 issue 的工作，同样会有人先看到。

### 4. 哪些标签下还有空位

「大家都从 `good first issue` 开始，所以它最挤」听起来合理，实际要数一数才知道：

![各标签下有多少 issue 还没有关联的 open PR](/img/in-post/finding-your-entry-point-in-open-source-free-slots.svg)

**抽样方法**：每个标签取最新创建的 60 个 open issue，不足 60 个就全取；看 GitHub 记录的交叉引用里有没有本仓库的 open PR，一个都没有就算空位。没有链 issue 的 PR 会漏掉，只是提到这个 issue 的 PR 会被算进去，所以比例是近似值。

**说明**：

- **最挤的是 `actionable`，60 个里一个空位都没有**。它们全是 12 天之内开的，说明新 issue 一标成 `actionable`，PR 马上就到。
- **`good first issue` 有一半以上看起来空着，但多半是老 issue**，最早的开于 2018 年。空着往往有原因：方向没定，或者比标签暗示的难。
- **最空的是 `needs reproduction`，60 个里有 55 个**；其次是 `skipped`。它们要先花一两个小时复现或读日志，还不能直接发 PR，所以没有人抢。
- **vLLM 的两个新人标签也接近满员**，`ci-failure` 剩下的空位多半要特定的硬件。

所以第一次贡献最稳妥的入口，是**把一个 `needs reproduction` 推进到 `actionable`**。你最了解这个问题，等它变成 `actionable`，你也已经准备好了补丁。

### 5. 选定与下一步

选定 D1，PyTorch #211314。按判断链，下一步是复现：

1. **先看问题还在不在**。issue 开出后，#209741、#211585、#192419 三个改动碰过相关的代码，其中 #211585 直接改了 resume function。在最新的 main 上跑：

   ```bash title="复现 test_freevars：单独跑一次，再和整个文件一起跑"
   python test/dynamo/test_resume.py -k test_freevars
   python test/dynamo/test_resume.py
   ```

2. **读失败日志，看断言停在哪一行**。这个测试编译一个函数后，在测试模块的 `globals()` 里找名字以 `__resume_at` 开头的项，并断言只有一个：

   ```python title="test/dynamo/test_resume.py：test_freevars（节选）"
   opt_fn(torch.randn(10))
   entries = [v for k, v in list(globals().items()) if k.startswith("__resume_at")]
   self.assertEqual(len(entries), 1)
   ```

   一个猜测是：同一个进程里有别的运行也往这里留下了同类的名字，数量就不是 1 了。CI 会重跑失败的测试，所以值得先查重跑的情况。这只是读代码得到的猜测，要靠日志和复现来证实。
3. **把结果贴到 issue 里**：commit、命令、输出、失败的那一行；如果已经不再失败，也写明是在哪个 commit 上不失败的。
4. **问一句**：如果原因是这个，改测试的隔离方式可以吗？等 maintainer 换上 `actionable`，或者表示同意，再写 PR。

从一个选定的切入点到能被合入的 PR，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。换一个项目，规则写在哪里、怎样最快读懂，见[《读懂一个新项目的贡献规则——以 SGLang 为例》](/reading-contribution-rules-of-a-new-project.html)。

## 十、本文小结

### 1. 要点回顾

- **核心问题**
  - maintainer 最想要的，是他们已经决定要做、写清了要什么、自己没时间做的事：PyTorch 的 `actionable` 加一句 "I'd review a proper fix for this ..."，vLLM 的 `help wanted` 加分步骤的正文。
  - 判断一周后会不会被关，看这几样：是否已修好、标签状态、maintainer 最后一条评论、open PR 数、规模与 RFC 门槛、硬件、项目政策。
- **标签**
  - PyTorch 有五个状态：`needs reproduction`、`needs research`、`needs design`、`actionable`、`won't fix`。没有写权限的人，到 `actionable` 才发 PR。
  - PyTorch 的 PR 按路径打标（`labeler.yml`），issue 由分诊 bot 打标，再由标签推出标签（`label_to_label.yml`），`module: dynamo` 就这样进了 `oncall: pt2` 的队列。
  - vLLM 没有状态机；PR 按路径或标题打标，issue 按关键词打标。找新模型的需求，按标题 `[New Model]:` 搜。
- **RFC**
  - PyTorch：`pytorch/rfcs` 仓库，`draft` → `commenting` → 主仓 issue。已接受但没人实现的 RFC 是入口。
  - vLLM：`750-RFC.yml`，意见期通常至少一周；超过 500 行的架构改动（不含 kernel、数据、配置、测试）要先开。
  - roadmap 里没打勾的项，要读评论才知道有没有人做。
- **CI 失败**
  - vLLM：Dashboard、`failures.md`、`450-ci-failure.yml`、`ci-fetch-log.sh`。
  - PyTorch：HUD、bot 自动开的 `DISABLED` issue。关闭 issue 会恢复运行测试，但关闭不等于修好。
- **性能回归**
  - 报告五要素：版本对、复现脚本、硬件和环境、数字、范围。安装方式也要写。
- **文档与类型**
  - 单个 typo 不受欢迎。改内容的来源，不改其中一处的结果。
- **不起眼但有价值**
  - 补测试、清理到期的弃用项、把复现写成测试、测量。测出没有差别也算完成。
- **先讨论再动手**
  - 先查已合入的修复，再跑三条查重命令，最后看有没有动手的信号。认领留言带上核对结果、定位、方案、规模和一个问题。
  - vLLM 每人最多 6 个 open PR；PyTorch 带 `agents-banned` 的 issue 不能用 agent 修。
- **清单**
  - 九月的六个候选没有一个能直接动手；十二月的六个里选定一个，第一步是复现。
  - 最挤的是 `actionable`，最空的是 `needs reproduction`。

### 2. PyTorch 与 vLLM 对照

| 环节 | PyTorch | vLLM |
|---|---|---|
| 「欢迎 PR」的信号 | `actionable`，打标的 maintainer 承诺 review | `help wanted` 加分步骤的正文 |
| 状态机 | 五个状态，写在 `CONTRIBUTING.md` | 无；靠 `stale` 的 90 + 30 天 |
| 自动打标 | PR：路径 → 标签<br/>issue：分诊 bot，再由标签推标签 | PR：路径或标题 → 标签<br/>issue：关键词 → 标签 |
| RFC 载体 | 独立仓库的 Markdown 文件 + PR | issue 模板 |
| RFC 门槛 | "too large to discuss on a feature-request issue" | 超过 500 行（不含 kernel、数据、配置、测试） |
| CI 失败入口 | bot 自动开 issue，人修 | 人用模板开 issue，看板跟踪 |
| 性能 issue | 通用的 bug 模板 + 标签 | 专用模板 |
| 回归的快速通道 | cherry-pick 到发布分支，`-c regression` | `release_process.md` 的 Cherry-Pick Criteria 第一条就是回归修复 |
| typo PR | 必须关联 `actionable` 的 issue，或有 maintainer 支持 | 明文不接受，违规可能被封禁 |
| 查重 | 没有写明命令，同样的 `gh` 命令可用 | 三条命令；重复就停手 |
| 同时 open 的 PR | 没有写明上限 | 最多 6 个（没有写权限者） |
| 没人理的 PR | 60 天标 `Stale`，再 30 天关闭 | 90 天标 `stale`，再 30 天关闭 |

Table: 选题各环节的 PyTorch 与 vLLM 对照

### 3. 本篇涉及的文件位置

| 主题 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|
| 标签自动化 | `.github/labeler.yml`<br/>`.github/label_to_label.yml`<br/>`CODEOWNERS` | `docs/contributing/labels.md`<br/>`.github/mergify.yml`<br/>`.github/workflows/issue_autolabel.yml`<br/>`.github/workflows/stale.yml` |
| issue 模板 | `.github/ISSUE_TEMPLATE/`：<br/>`bug-report.yml`、`pt2-bug-report.yml`<br/>`feature-request.yml`、`release-feature-request.yml`<br/>`documentation.yml`、`deprecation.yml`<br/>`ci-sev.md`、`disable-ci-jobs.md`、`disable-autorevert.md` | `.github/ISSUE_TEMPLATE/`：<br/>`100-documentation.yml`、`200-installation.yml`、`300-usage.yml`<br/>`400-bug-report.yml`、`450-ci-failure.yml`<br/>`500-feature-request.yml`、`700-performance-discussion.yml`、`750-RFC.yml` |
| PR 模板 | `.github/PULL_REQUEST_TEMPLATE.md` | `.github/PULL_REQUEST_TEMPLATE.md` |
| 贡献规则 | `CONTRIBUTING.md`："Issue and PR Workflow"、"AI-Assisted Development"<br/>`AI_POLICY.md` | `AGENTS.md`："Contribution Policy (Mandatory)"<br/>`docs/contributing/README.md`<br/>`docs/contributing/agent-workflow.md` |
| RFC | `pytorch/rfcs` 仓库的 `README.md`、`RFC-0000-template.md` | `.github/ISSUE_TEMPLATE/750-RFC.yml` |
| CI 失败 | `CONTRIBUTING.md`："CI failure tips"<br/>`torch/testing/_internal/common_utils.py` | `docs/contributing/ci/failures.md`<br/>`.buildkite/scripts/` 下的 `ci-fetch-log.sh`、`ci-clean-log.sh`、`rerun-test.sh` |
| 性能 | `benchmarks/` | `vllm bench`、`benchmarks/kernels/`<br/>`.buildkite/performance-benchmarks/` |
| 弃用 | `.github/ISSUE_TEMPLATE/deprecation.yml` | `docs/contributing/deprecation_policy.md` |
| 发布与回归修复 | `RELEASE.md` | `docs/contributing/release_process.md` |

Table: 本篇涉及的文件位置

## 十一、自测

1. PyTorch 的 issue 有哪五个状态标签？外部贡献者在每个状态能做什么？

   <details markdown="1"><summary>答案</summary>

   `needs reproduction`：复现它；`needs research`：提供证据；`needs design`：提出设计；`actionable`：发 PR，打标的 maintainer 愿意 review；`won't fix`：终态，不用做。它们不是必须依次走完的一条线。没有写权限的人在 `actionable` 之前发 PR，除非有 maintainer 事先同意，否则会被自动关闭。

   </details>

2. 你想找 vLLM 的新模型需求，点了 Job Board 里的 "New model requests"，列表是空的。为什么？应该怎样找？

   <details markdown="1"><summary>答案</summary>

   这个链接按 `new-model` 标签过滤 issue，而 `mergify.yml` 里打 `new-model` 的规则只对 PR 生效，issue 没有规则去打它。没有自动规则的标签，实际上大多不会有人打。按标题搜 `[New Model]:` 才能找到。

   </details>

3. vLLM 与 PyTorch 各在什么情况下要求先写 RFC？流程各是什么？

   <details markdown="1"><summary>答案</summary>

   vLLM：超过 500 行的架构改动，不算 kernel、数据、配置和测试；用 `750-RFC.yml` 开 issue，写 Motivation 和 Proposed Change，意见期通常至少一周。PyTorch：大到在 feature-request issue 里讨论不清的设计；在 `pytorch/rfcs` 按模板开 PR，标签从 `draft` 换到 `commenting`，再到主仓开 issue。判断时不要只看行数，要看有没有需要 maintainer 拍板的设计决策。

   </details>

4. 一个 `DISABLED test_xxx` 的 issue 已经关闭，能说明这个测试修好了吗？

   <details markdown="1"><summary>答案</summary>

   不能。关闭 issue 只是让测试恢复运行。#195960 因为「CI 是绿的」被关闭，十几天后 bot 又抓到失败，重新打开了它。要看关闭它的是一个修复 PR，还是有人关掉试试。

   </details>

5. 一个 issue 带 `actionable`，没有 open PR，maintainer 还留言说愿意 review。动手之前还差哪一步？

   <details markdown="1"><summary>答案</summary>

   查它是不是已经修好了。#183036 满足全部三个条件，但修复早在两个多月前就合入了，只是没有链到 issue。用 `gh pr list --state closed --search "label:Merged <关键词>"` 查，再打开 main 上的源码确认问题还在。然后才是规模、硬件和项目政策。

   </details>

6. `actionable` 和 `needs reproduction`，哪个更适合作为第一次贡献的入口？

   <details markdown="1"><summary>答案</summary>

   抽样时，最新 60 个 `actionable` 全部已有 open PR，最新 60 个 `needs reproduction` 有 55 个没有。后者还不能直接发 PR，但把复现做扎实、写成最小测试贴出来，不需要权限，也很少撞车；等它变成 `actionable`，你已经是最了解它的人。

   </details>

[^q0]: 他们已经决定要做、写清了要什么、自己没时间做的事。PyTorch 里是带 `actionable` 标签、或 maintainer 写了 "I'd review a proper fix for this ..." 的 issue；vLLM 里是 `help wanted` 加分步骤正文的 issue，以及 Job Board 上的任务（[第二章](#二标签maintainer-表达想要什么的主渠道)）；还有已接受但没人实现的 RFC（[第三章](#三rfc-与-roadmap大改动从哪里开始)）。标签之外有几类稳定的需求：CI 失败（[第四章](#四ci-失败低风险高感谢度的切入点)），带数字的性能回归报告（[第五章](#五性能回归带数字的报告本身就是贡献)），成体系的文档与类型批次（[第六章](#六文档类型与不欢迎单个-typo)），以及补测试、清理弃用、复现和测量（[第七章](#七不起眼但有价值的工作)）。不受欢迎的是单个 typo 和孤立的格式改动。
[^q1]: 动手前依次核对：**是不是已经修好**，查已合入的 PR，再看 main 上的源码；**有没有人在做**，跑三条查重命令；**有没有动手的信号**，PyTorch 是 `actionable` 或 maintainer 事先同意，vLLM 是 `help wanted` 或 maintainer 一句 "Sure"；**规模**，vLLM 超过 500 行的架构改动、PyTorch 的大设计要先走 RFC；**硬件**，你没有的卡上的问题做不完；**项目政策**，单个 typo 不收，vLLM 每人最多 6 个 open PR，PyTorch 带 `agents-banned` 的 issue 不能用 agent 修。查重结论只在当天有效，每次推送前重查。见[第八章](#八先讨论再动手以及查重)的打分表和判断链。
