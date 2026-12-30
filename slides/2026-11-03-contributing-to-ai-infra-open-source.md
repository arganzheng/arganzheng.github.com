---
layout: slides
title: "AI-Infra 开源贡献指南"
subtitle: "系列精华 · 读懂 → 找到 → 做出 → 两个真实 PR，以 PyTorch 与 vLLM 为例"
permalink: /slides/contributing-to-ai-infra-open-source.html
series: contributing-to-ai-infra-open-source
date: 2026-11-03 23:30:00 +0800
author: arganzheng
description: "《AI-Infra 开源贡献指南》系列的分享用幻灯片：两小时内定位百万行仓库里的一个函数、maintainer 最希望有人做的是哪类 issue、reviewer 十分钟要确认的四件事、PyTorch #185344 与 vLLM #47272 两个真实 PR 的时间花在哪。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **maintainer 的 review 时间是项目最稀缺的资源，所有规则都是为了保护它**；细节会变，这条逻辑不变——理解了它就能在规则变化后自己推导出新的做法。

| | PyTorch | vLLM |
|---|---|---|
| 历史 | 十年、治理成熟 | 两年、规则快速演化 |
| 发布 | 约 2 个月 | 约 2 周 |
| CI | 全跑、bot 合入 | 按需跑（`/ci run`）、maintainer 手动合入 |
| 门槛 | 2000 行硬上限、33 条 merge rule | 6 个 open PR 上限、DCO 每个 commit |

四篇按一次贡献的自然顺序：**读懂 → 找到 → 做出 → 看两个完整实例**。

<aside class="notes" markdown="1">
总纲：/contributing-to-ai-infra-open-source.html。
</aside>

---

## 四篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    C1["01 读懂一个百万行代码库：地图、入口、生成代码、构建、测试、历史"] --> C2["02 找到切入点：标签、RFC、CI 失败、性能回归；先讨论、查重"]
    C2 --> C3["03 做出能被合入的改动：最小 diff、测试、lint、描述、CI、review"]
    C3 --> C4["04 两个真实 PR 的走读：PyTorch #185344 · vLLM #47272——前三篇的规则在时间线上各出现在哪"]
```

---

## 01 · 读懂一个百万行的代码库：两小时定位到一个函数

**靠有目标的检索；构建是为了工具链、放最后**

| | PyTorch | vLLM |
|---|---|---|
| 地图（依赖只向下） | `c10/` → `aten/` → `torch/csrc/` → `torch/` | `csrc/` → `vllm/` |
| 登记表 | `native_functions.yaml` | `pyproject.toml` / `torch_bindings.cpp` |
| 生成代码 | `ATen/ops/*.h`、`.pyi` 由 `torchgen` 生成 | `torch.ops._C.<op>` 在 `.so` 里 |

<aside class="notes" markdown="1">
原文 /reading-a-million-line-codebase.html。
结论原文：靠**有目标的检索**——提取符号 → 画地图 → `rg` → 找登记表 → 沿链追 → 识别生成代码 → 读测试 → 读历史；**构建是为了工具链，可选、放最后**。
</aside>

<!-- v -->


### 另一条贯穿线：四档寿命

| 档 | 例子 | 用错的样子 |
|---|---|---|
| 当场作废 | 本地 lint、CI 的绿、`ready` / `ciflow/*`、open PR 数 | 当成永久：第一次查到的「无 open PR」 |
| 几天 | 查重结论、Feedback Period、`stale` 90+30 | 把查重当成动手前的一次仪式 |
| 几个月 ~ 按年 | `actionable`、标签体系、目录分层、发布节奏 | 把按月的那几格当常识背下来 |
| 永久 | 代码、测试、commit message、PR 描述 | 当成一次性：注释里留「Authored with Claude」 |

**只有四样会被未来的人读到**：代码、测试、commit message、顺着链接找回的 PR 描述——正是 01 教你去读的四样。

<aside class="notes" markdown="1">
#185344 的三条 review 意见没有一条关于算法：署名放描述不放代码、注释里的数字与描述对齐、说清 Blackwell 指哪块卡——reviewer 做的事，正是把一次性的东西从永久那一档里拿出来。

还有一类从来不留痕：读过没改的文件、force-push 覆盖掉的版本、提交前跑过哪些测试、PR 开出前的 27 天与 63 天——这是贡献日志存在的理由。详见系列总结三、5。
</aside>

---

## 常见误区

- 引言案例：不用构建就得出「已在 v2.10.0 修复」
- 「`rg` 找不到 `def`、头文件不存在，说明仓库不完整」——是生成代码；回登记表

<!-- v -->

### 合入 main 之后进哪一版

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    M["合入 main"] --> Q1{"release branch<br/>切了吗？"}
    Q1 -->|"没切"| N["<b>进这一版</b><br/>PyTorch cut 后 3–4 周发布<br/>vLLM 文档写 cut 后 1–2 天<br/>（v0.28.0 基点早 9 天）"]
    Q1 -->|"切了"| Q2{"符合 cherry-pick 准则？<br/>regression / critical"}
    Q2 -->|"是"| CP["<b>cherry-pick</b><br/>PyTorch：tracker issue 提名<br/>vLLM：v0.28.0 收了 13 个"]
    Q2 -->|"新功能"| NX["<b>等下一版</b><br/>PyTorch 约 2 个月<br/>vLLM 约 2 周"]
```

<aside class="notes" markdown="1">
两份 RELEASE.md 合成的判断：branch cut 与 cherry-pick 准则决定改动进哪一版。PyTorch 用 `@pytorchbot cherry-pick -c <类别>`；vLLM "No feature work allowed for cherry picks"。vLLM 文档写 branch cut 在发布前 1–2 天，但 v0.28.0 的分支基点是 08-17 的 main、08-20 到 08-24 收了 13 个 commit、08-26 发布：进没进某一版以 tag 为准。原文 /reading-a-million-line-codebase.html 第七章。
</aside>

---

## 02 · 找到切入点：maintainer 最希望有人做的是哪类

**接「已决定要做、写清要求、自己没时间」的活**

| 信号 | PyTorch | vLLM |
|---|---|---|
| 标签 | 682 个，`actionable` 396 占不到 3%；四种状态标签 | 63 个；`closed-as-slop` 已打在 97 个 PR 上 |
| RFC 门槛 | 设计决策 | > 500 LOC（不含 kernel / data / config / test） |
| stale | 90 + 30 天 | |
| 查重 | #191394 下挂着 16 个 open PR | |

<aside class="notes" markdown="1">
原文 /finding-your-entry-point-in-open-source.html。
结论原文：**他们已决定要做、写清了要什么、自己没时间做的事**；预测「一周后会不会被关」看六个信号：标签状态、maintainer 最后一条评论、open PR 数、规模与 RFC 门槛、硬件、项目政策。
</aside>

<!-- v -->


### 常见误区

- 「issue 还 open 就是没人在做」——三条查重命令看 open PR 数与最后一条评论；`good first issue` 是最挤的池子
- 「typo PR 是最安全的第一个 PR」——vLLM 明文不接受 busywork；做成有范围、有依据、能说出「怎么找全」的 systematic 批次

<!-- v -->

### PyTorch issue 的状态：只有 actionable 才写 PR

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart LR
    TR["<b>triage</b><br/>打 module: 标签"] --> R["<b>needs reproduction</b><br/>你：复现、写最小测试"]
    TR --> S["<b>needs research</b><br/>你：提供证据"]
    TR --> D["<b>needs design</b><br/>你：提出设计"]
    TR --> A
    R -->|"maintainer 确认"| A["<b>actionable</b><br/>打标的 maintainer 愿意 review"]
    S -->|"决定要做"| A
    D -->|"认可设计"| A
    A --> PR["你写 PR"]
    style A fill:#eefaf0,stroke:#4d9a5c
```

<aside class="notes" markdown="1">
RFC-0058（pytorch/rfcs #106，截至 2026-09 仍 open）给每个状态的定义：等任何人做什么、等 maintainer 做什么。actionable 之前发 PR，wiki 说会被关。另有 not planned：有效但 ROI 太低。原文 /finding-your-entry-point-in-open-source.html 第二章。
</aside>

---

## 03 · 做出一个能被合入的改动：reviewer 十分钟要确认四件事

**PR 四样各答一问：diff、描述、测试、CI**

| | PyTorch | vLLM |
|---|---|---|
| 大小 | 2000 行硬上限 | 6 个 open PR 上限 |
| lint | 61 个 linter | pre-commit；需 `verified` / `ready` 或 ≥ 4 个合入 PR 才自动跑 |
| CI | 148 个 workflow、48 个 `ciflow/*`、33 条 merge rule | 35 个 test_area；测试任务要 `/ci run`，新 commit 不自动重跑 |
| 催 | 4 个工作日 | 2–3 天 / 7 天 |
| 签名 | CLA | DCO 每个 commit |

<aside class="notes" markdown="1">
原文 /landing-a-mergeable-change.html。
结论原文：**改了什么且只改了这一件**（diff）、**为什么改怎么验证**（描述）、**怎么证明对怎么防回归**（测试）、**有没有弄坏别的**（CI）——四样各答一个问题。
</aside>

<!-- v -->


### 常见误区

- 「vLLM 的 PR 开出来 CI 是灰的，等它自己跑」——本地 `pre-commit run --all-files`；等 reviewer 敲 `/ci run`；每次 push 后重新敲

<!-- v -->

### 一个外部 PR 每一步由谁推动

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart TB
    subgraph PT["PyTorch"]
    direction LR
    P2["作者开 PR<br/>Fixes #N"] --> P3["pull + Lint<br/>自动跑"] --> P4["triage<br/>分派 reviewer"] --> P5["review<br/>ciflow/* 加跑"] --> P6["@pytorchbot merge<br/>trymerge 校验"]
    end
    subgraph VL["vLLM"]
    direction LR
    V2["作者开 PR<br/>[Tag] + -s"] --> V3["测试不跑<br/>pre-commit 也要标签"] --> V4["reviewer<br/>/ci run 或 ready"] --> V5["review<br/>push 后重敲 /ci run"] --> V6["maintainer<br/>squash merge"]
    end
    PT ~~~ VL
    style V3 fill:#fff6e0,stroke:#d4a017
    style V4 fill:#fff6e0,stroke:#d4a017
```

<aside class="notes" markdown="1">
新贡献者最容易以为「卡住了」的是标黄的两格：vLLM 的测试在 reviewer 动手前一个都不跑，pre-commit 也要 verified / ready 标签或作者 ≥4 个合入 PR。PyTorch 的 `@pytorchbot merge` 还要过 merge_rules.yaml、release notes 标签、mandatory checks 与 ci: sev 四类检查。原文 /landing-a-mergeable-change.html 第一、七、十章。
</aside>

---

## 04 · 两个真实 PR：时间花在哪里

**小 PR 的时间不在写代码——在数据与等待**

| | PyTorch #185344 | vLLM #47272 |
|---|---|---|
| diff | +104 −0 | +109 −16 |
| 时间线 | 27 天采 3792 个点 → PR 5 天 | 47 天无 review、**未 ping** |
| review | 3 小时 42 分收到；三条意见全是注释与来源 | 6 个自己引入的 CI 失败 |
| 合入 | `merge -i`，进 v2.13.0 | 合入 08-20，**不在 v0.28.0**（分支基点 08-17） |

<aside class="notes" markdown="1">
原文 /two-real-prs-pytorch-and-vllm.html。
结论原文：小 PR 的时间**不在写代码**——PyTorch 那个在**数据**（正常成本），vLLM 那个在**等待**（大半可省）。
</aside>

<!-- v -->


### 常见误区

- 「review 意见是在检查算法对不对」——提交前用描述里的数字校对代码注释；署名放描述不放代码
- 「合入了就在最新版里」——`git tag --contains <sha>`；`merge-base --is-ancestor` 核对

<!-- v -->

### PR 阶段的时间去了哪里

| 归类 | PyTorch #185344 | vLLM #47272 |
|---|---:|---:|
| 等 review | ≈ 1 天 6 小时 | **≈ 49 天**（一段 47 天） |
| 往返 | ≈ 1.5 小时 | ≈ 8 小时 |
| CI 处理 | ≈ 20 分钟 | ≈ 4 小时 |
| 作者工作 | **≈ 4 天**（补 fp64 验证） | < 1 天 |
| PR 历时 | 5 天 6 小时 | 49 天 18 小时 |

<aside class="notes" markdown="1">
PR 阶段 49 天 18 小时：等 review 约 49 天、往返约 8 小时、CI 约 3 小时、作者工作不到 1 天。PyTorch #185344 正好相反：5 天里最长的一段是作者在 CUDA 13.2 上补做的 fp64 验证（3 天 22 小时）。原文 /two-real-prs-pytorch-and-vllm.html 第六章。
</aside>

---

## 一条贯穿线：每条规则保护的是 review 时间

| 规则 | 省了 reviewer 什么 |
|---|---|
| 先讨论、查重 | 不 review 一个会被关的 PR |
| RFC 门槛 | 设计决策一次拍板，不在 diff 里反复 |
| 最小 diff、一件事 | 十分钟能看完 |
| 描述写数字与验证方法 | 不用自己复现 |
| 测试 + lint 本地过 | 不当人肉 CI |
| `/ci run` 门槛、6 个 open PR 上限 | CI 机器时间也是 review 时间 |
| 不接受 busywork、`closed-as-slop` | 不 review 没有价值的改动 |

---

## 常见误区

- 「`rg` 找不到 `def` 说明仓库不完整」——生成代码，回登记表
- 「issue 还 open 就是没人在做」——看 open PR 数
- 「代码写得多就要 RFC」——标准是有没有设计决策
- 「typo PR 最安全」——vLLM 不接受 busywork
- 「vLLM 的 CI 会自己跑」——要 `/ci run`
- 「review 是在检查算法」——多半是注释、来源、范围
{: .fragments}

---

## 四个出口

| 篇 | 一个判据 |
|---|---|
| 01 | 地图 + 登记表 + `rg`；构建放最后 |
| 02 | 已决定、写清了、没时间；六个预测信号 |
| 03 | diff / 描述 / 测试 / CI 各答一个问题 |
| 04 | 数据是正常成本，等待可省——ping |

---

## 下一步

- **往下**：《C++ 在 AI-Infra：工具链（上 / 中 / 下）》、《ML 编译器内部：编译器开发者的工作台》
- **往旁**：《PyTorch 深度实践：PyTorch 的工程体系》——被贡献的那个工程体系长什么样；《大模型推理系统揭秘》——被贡献的那个引擎
- 原文总纲：`/contributing-to-ai-infra-open-source.html`；通关自测在系列总结
