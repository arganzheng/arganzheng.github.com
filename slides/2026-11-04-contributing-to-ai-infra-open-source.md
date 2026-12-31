---
layout: slides
title: "AI-Infra 开源贡献指南"
subtitle: "系列精华 · 读懂 → 找到 → 做出 → 两个真实 PR → 换一个项目，以 PyTorch、vLLM、SGLang 为例"
permalink: /slides/contributing-to-ai-infra-open-source.html
series: contributing-to-ai-infra-open-source
date: 2026-11-04 23:30:00 +0800
author: arganzheng
description: "《AI-Infra 开源贡献指南》系列的分享用幻灯片：两小时内定位百万行仓库里的一个函数、maintainer 最希望有人做的是哪类 issue、reviewer 十分钟要确认的四件事、PyTorch #185344 与 vLLM #47272 的时间花在哪、怎样用七个问题读懂 SGLang 的贡献规则。"
theme: white
transition: slide
---

## 这个系列的一句话主张

> **maintainer 的 review 时间是项目最稀缺的资源，所有规则都是为了保护它。**细节会变，这条逻辑不变。

| | PyTorch v2.16.0 | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|---|
| 谁放行 CI | 自动跑，首次贡献等批准 | reviewer 放行，之后作者发 `/ci run` | 每个 commit 都要批准 |
| 谁合入 | 作者发命令，机器人执行 | committer squash merge | 有写权限的人 |
| 硬门槛 | 1500 行；关联 `actionable` issue | 最多 6 个 open PR；每个 commit 签名 | 标题格式；三个必过项 |

<aside class="notes" markdown="1">
总纲：/contributing-to-ai-infra-open-source.html。数字查询于 2026-12-30。
</aside>

---

## 五篇怎么连起来

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    C1["<b>01 读懂</b><br/>两小时<br/>定位到一个函数<br/>搜报错、登记表<br/>测试、历史"] --> C2["<b>02 找到</b><br/>maintainer<br/>想要什么<br/>标签、RFC、CI 失败<br/>先查重"]
    C2 --> C3["<b>03 做出</b><br/>reviewer<br/>的十分钟<br/>diff、描述<br/>测试、CI"]
    C3 --> C4["<b>04 两个真实 PR</b><br/>时间花在哪里<br/>#185344：数据<br/>#47272：等待"]
    C3 --> C5["<b>05 换一个项目</b><br/>用七个问题<br/>查 SGLang 的规则<br/>记成一页规则卡"]
    C4 --> C5
```

<aside class="notes" markdown="1">
03 的规则有两个去处：04 放到两条真实时间线上验证；05 把规则变成七个问题，换到 SGLang 再查一遍。
</aside>

---

## 01 · 读懂一个百万行的代码库

**有目标地检索，两小时定位到一个函数**

![一句报错的三段文字各来自哪个源文件](/img/in-post/reading-a-million-line-codebase-error-to-source.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /reading-a-million-line-codebase.html。
先确认问题还在（issue 状态、已有 PR、最新版复现），再用报错里的固定文字搜索。引言案例 logaddexp：不构建就能得出「已在 v2.10.0 修复」。
</aside>

<!-- v -->

### 搜不到就查登记表

| | PyTorch | vLLM |
|---|---|---|
| 规模 | 约 2.2 万文件、560 万行 | 约 1 万文件、350 万行 |
| 登记表 | `native_functions.yaml`、`REGISTER_DISPATCH` | `pyproject.toml`、`csrc/torch_bindings.cpp` |
| 搜索在哪里断 | 构建时由 `torchgen` 生成的代码 | API server 与引擎之间的进程边界 |
| 断了怎么办 | 回到 yaml 或 `.pyi.in` | 搜消息类型 |

<aside class="notes" markdown="1">
头文件 ATen/ops/logaddexp_native.h 不在源码树里，是构建时生成的，不是仓库不完整。
</aside>

<!-- v -->

### 同一个算子，按设备取不同的 kernel

![logaddexp_stub 按设备存放的 kernel 指针](/img/in-post/reading-a-million-line-codebase-dispatch-stub.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
REGISTER_DISPATCH 按设备填表，调用时按输入所在设备取一格。
</aside>

<!-- v -->

### 一条请求跨两个进程

![一条请求在 vLLM 两个进程之间的路径](/img/in-post/reading-a-million-line-codebase-vllm-processes.svg){: style="max-height: 470px"}

<aside class="notes" markdown="1">
vllm serve → API server → ZMQ → EngineCore。IDE 跳转在 ZMQ 处断开。
</aside>

---

## 02 · 找到切入点

**接 maintainer 已决定要做、自己没时间做的事**

![各标签下有多少 issue 还没有关联的 open PR](/img/in-post/finding-your-entry-point-in-open-source-free-slots.svg){: style="max-height: 430px"}

<aside class="notes" markdown="1">
原文 /finding-your-entry-point-in-open-source.html。
2026-12-30 抽样：最新 60 个 actionable 全部已有 PR，needs reproduction 有 55 个空着。最稳的第一次贡献，是把一个 needs reproduction 推进到 actionable。good first issue 看似有空位，多数是老 issue。
</aside>

<!-- v -->

### PyTorch issue 的状态：到 actionable 才写 PR

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260}}}%%
flowchart LR
    TR["<b>triage</b><br/>打 module: 标签"] --> R["<b>needs reproduction</b><br/>你：复现、写最小测试"]
    TR --> S["<b>needs research</b><br/>你：提供证据"]
    TR --> D["<b>needs design</b><br/>你：提出设计"]
    TR --> A
    TR --> W["<b>won't fix</b><br/>有效，但不做"]
    R -->|"maintainer 确认"| A["<b>actionable</b><br/>打标的 maintainer 愿意 review"]
    S -->|"决定要做"| A
    D -->|"认可设计"| A
    A --> PR["你写 PR"]
    style A fill:#eefaf0,stroke:#4d9a5c
```

<aside class="notes" markdown="1">
五个状态写在 CONTRIBUTING.md 里（RFC-0058 已合入）。没有写权限、没有关联 actionable issue、也没写明支持的 maintainer，PR 会被自动关闭。
</aside>

<!-- v -->

### issue 还 open，不等于没人在做

![#191394 下修同一处泄漏的 24 个 PR，从开出到关闭](/img/in-post/finding-your-entry-point-in-open-source-pr-pileup.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
24 个 PR 修同一处，合入的是最早的 #191425。反过来，#183036 早已修好却空开四个月。查重顺序：先查已合入的修复，再查 open 的 PR。
</aside>

<!-- v -->

### 动手前看六个信号

| 信号 | 看什么 |
|---|---|
| 标签 | PyTorch 到 `actionable`；vLLM 看 `help wanted` 与 Job Board |
| 最后一条 maintainer 评论 | 几周内有效，几个月前的「欢迎 PR」要重新问 |
| 是否已修好、有没有人在做 | 先搜已合入的 PR，再搜 open 的 PR |
| 规模 | vLLM 超过 500 行的架构改动先开 RFC |
| 硬件 | 手上的卡能不能复现、能不能测出差别 |
| 项目政策 | `agents-banned`；vLLM 不收 busywork |

<aside class="notes" markdown="1">
标签之外的入口：CI 失败、性能回归、成体系的文档批次、补测试、复现、测量。
</aside>

---

## 03 · 做出一个能被合入的改动

**diff、描述、测试、CI，各答 reviewer 一个问题**

| | 回答的问题 | PyTorch | vLLM |
|---|---|---|---|
| diff | 只改了这一件吗 | 1500 行上限 | 架构改动超 500 行先开 RFC |
| 描述 | 为什么改、怎么验证 | Summary 只许人写 | Motivation / Modifications / Result |
| 测试 | 怎么证明对 | 设备无关的测试 | 贴修复前的失败输出 |
| CI | 弄坏别的了吗 | 69 个 linter；54 个 `ciflow/*` | 按改动的文件选任务 |
| 签名 | | CLA，签一次 | DCO，每个 commit |

<aside class="notes" markdown="1">
原文 /landing-a-mergeable-change.html。
reviewer 十分钟里要确认：改了什么且只改这一件、为什么改怎么验证、怎么证明对怎么防回归、有没有弄坏别的。
</aside>

<!-- v -->

### 一个外部 PR 每一步由谁推动

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 200}}}%%
flowchart TB
    subgraph PT["PyTorch"]
    direction LR
    P2["作者开 PR<br/>关联 issue"] --> P3["首次贡献<br/>等人批准 CI"] --> P4["自动 review<br/>先过一遍"] --> P5["人 review<br/>并批准"] --> P6["作者发<br/>@pytorchbot merge"]
    end
    subgraph VL["vLLM"]
    direction LR
    V2["作者开 PR<br/>[Tag] + 签名"] --> V3["reviewer 放行<br/>CI"] --> V4["review"] --> V5["作者每次 push 后<br/>重发 /ci run"] --> V6["committer<br/>squash merge"]
    end
    PT ~~~ VL
    style P3 fill:#fff6e0,stroke:#d4a017
    style P5 fill:#fff6e0,stroke:#d4a017
    style V3 fill:#fff6e0,stroke:#d4a017
    style V4 fill:#fff6e0,stroke:#d4a017
    style V6 fill:#fff6e0,stroke:#d4a017
```

<aside class="notes" markdown="1">
标黄是要等别人的步骤。PyTorch 等 reviewer 超过一周可以提醒，vLLM 是 7 天。灰色的 check 是没跑，不是通过。
</aside>

<!-- v -->

### 批准了为什么仍合不进

![一个 PR 改两个文件，逐条规则试一遍：按路径的规则都没有匹配全部文件，兜底规则里没有这位批准人](/img/in-post/landing-a-mergeable-change-merge-rule-match.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
同一条规则既要匹配全部文件，又要有它名单里的人批准。机器人查四类：全局暂停、批准人、标签、必过的 check。
</aside>

<!-- v -->

### vLLM 按改动的文件选 CI 任务

![改 csrc 的 PR 与改 entrypoints 的 PR，各命中哪些 step 的依赖路径](/img/in-post/landing-a-mergeable-change-source-file-dependencies.svg){: style="max-height: 480px"}

<aside class="notes" markdown="1">
改 csrc/ 会命中很多 step，并触发全部 AMD 任务。分支落后时 /ci run 会拒绝。
</aside>

<!-- v -->

### 合入 main 之后进哪一版

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    M["合入 main"] --> Q1{"发布分支<br/>切了吗？"}
    Q1 -->|"没切"| N["<b>进这一版</b><br/>PyTorch 切后约 3 周发布<br/>vLLM 切后几天到九天"]
    Q1 -->|"切了"| Q2{"是回归或<br/>严重问题的修复？"}
    Q2 -->|"是"| CP["<b>提名 cherry-pick</b><br/>由 release 负责人决定"]
    Q2 -->|"否"| NX["<b>等下一版</b><br/>PyTorch 约 2 个月<br/>vLLM 约 2 周"]
```

<aside class="notes" markdown="1">
PyTorch 2.16：11-30 切分支，12-18 发布。命令：@pytorchbot cherry-pick --onto release/2.16 --fixes <issue> -c regression。进没进某一版以 tag 为准。原文 /landing-a-mergeable-change.html 第十一章。
</aside>

---

## 04 · 两个真实 PR：时间花在哪里

**小 PR 的时间不在写代码，在数据与等待**

| PR 阶段 | PyTorch #185344 | vLLM #47272 |
|---|---:|---:|
| 作者 | 有写权限 | 第一次给 vLLM 提 PR |
| diff | +104 −0 | +109 −16 |
| 等 review | 约 1 天 5 小时 | **约 40 天** |
| 等作者 rebase | 无 | 约 9 天 |
| 作者工作与往返 | **约 4 天**（补测） | 约 10 小时 |
| PR 历时 | 5 天 6 小时 | 49 天 18 小时 |
| 进的版本 | v2.13.0 | v0.29.0 |

<aside class="notes" markdown="1">
原文 /two-real-prs-pytorch-and-vllm.html。
PyTorch 那个在数据，是正常成本。vLLM 那个在等待：47 天没有 maintainer 评论，作者没有点名问过。CI 处理分别约 19 分钟和 3 小时。
</aside>

<!-- v -->

### #185344：LU 分解从哪个大小起换库

![float32 下新旧规则的切换点与 issue 实测的交叉区间](/img/in-post/two-real-prs-pytorch-and-vllm-crossover.svg){: style="max-height: 460px"}

<aside class="notes" markdown="1">
3792 个采样点选对 97.5%，选错最多慢 1.81 倍。三条行内意见都关于注释：数字、显卡型号、AI 署名。
</aside>

<!-- v -->

### #47272：50 块里只有 49 块能用

![50 块里只有 49 块能用，800 个 token 的请求差一块](/img/in-post/two-real-prs-pytorch-and-vllm-null-block.svg){: style="max-height: 440px"}

<aside class="notes" markdown="1">
null block 占掉一块，启动检查却按全部块算。第一轮 CI 的 6 个失败看着无关，全是这次改动引入的。
</aside>

<!-- v -->

### 新人能照做什么

| 靠写权限的做法 | 新人的替代做法 |
|---|---|
| 接没有 `actionable` 的 issue | 先在 issue 里说明方案，请 maintainer 打标签 |
| 直接打 `ciflow` 标签 | 等首次批准，或请 reviewer 加 |
| `merge -i` 忽略失败的 check | 写清无关的证据，请 reviewer 代发 |
| 第一次 `/ci run` | 请 reviewer 放行，之后自己发 |

<aside class="notes" markdown="1">
合入了不等于在最新版里：#47272 合入六天后 v0.28.0 发布，不含它，因为发布分支三天前就切了。用 git tag --contains 核对。
</aside>

---

## 05 · 读懂一个新项目的贡献规则

**规则会失效，七个问题能带走**

![SGLang v1.0.1 里七个问题各查哪个文件](/img/in-post/reading-contribution-rules-of-a-new-project-question-to-file.svg){: style="max-height: 450px"}

<aside class="notes" markdown="1">
原文 /reading-contribution-rules-of-a-new-project.html。
GitHub 自动指向的 docs/CONTRIBUTING.md 在 SGLang 是没改过的模板。合入条件用 gh api repos/<仓库>/rules/branches/main 查。
</aside>

<!-- v -->

### 推送一次之后，在哪一步等人

![没有写权限的作者推送一次之后，三个项目各在哪一步等人](/img/in-post/reading-contribution-rules-of-a-new-project-after-a-push.svg){: style="max-height: 490px"}

<aside class="notes" markdown="1">
SGLang 的批准只对那一个 commit 有效，所以要在本地改好再推。45 个首次贡献的 PR 从开到合入中位数 21 天，放行 CI 之后中位数 1.4 天。
</aside>

<!-- v -->

### 文字和实际不一致时听谁的

1. **机器检查的条件**：不满足就合不进
2. **最近合入的外部 PR**：现在实际怎么做
3. **`main` 上较新的文字**：看 `git log` 的日期
4. **问人**：前三步仍说不清时

<aside class="notes" markdown="1">
例子：指南让补测试，45 个 PR 里却有 10 个被 maintainer 删减了测试，随后规则文字也改成默认不加。结果记成一页规则卡，带出处和查询日期。
</aside>

---

## 一条贯穿线：每条规则保护的是 review 时间

| 规则 | 省了 reviewer 什么 |
|---|---|
| 先讨论、查重 | 不 review 一个会被关的 PR |
| RFC 门槛 | 设计决策一次拍板，不在 diff 里反复 |
| 一个 PR 一件事 | 十分钟能看完 |
| 描述写数字与验证方法 | 不用自己复现 |
| 本地先过测试与 lint | 不替作者查低级错误 |
| 自动 review、标题检查 | 机器能看的先让机器看 |
| 不收 busywork、`closed-as-slop` | 不 review 没有价值的改动 |

<!-- v -->

### 另一条贯穿线：每样东西能用多久

| 有效期 | 例子 |
|---|---|
| 当场作废 | 本地 lint、CI 的绿、`ready`、SGLang 的 CI 批准 |
| 几天到几周 | 查重结论、RFC 意见期、stale 倒计时 |
| 几个月到按版本 | `actionable`、贡献规则、构建命令、发布节奏 |
| 永久 | 代码、测试、commit message、PR 描述 |
| 从不留痕 | 读过没改的文件、force-push 覆盖的版本 |

<aside class="notes" markdown="1">
很多麻烦来自把有效期弄错：查重一次就当成永久；注释会一直留着，却当成一次性的。从不留痕的那些，靠贡献日志记下来。完整的表在系列总结第三章。
</aside>

---

## 常见误区

- 「`rg` 找不到定义，说明仓库不完整」：是生成代码，回登记表
- 「issue 还 open 就是没人在做」：先查已合入，再查 open 的 PR
- 「`actionable` 才有位置」：最新 60 个全有 PR，空位在 `needs reproduction`
- 「CI 是灰的，等它自己跑」：灰色是没跑，去找能放行的人
- 「批准了就能合」：同一条规则要匹配全部文件和批准人
- 「合入了就在最新版里」：用 `git tag --contains` 核对
{: .fragments}

---

## 五篇各带走一个判据

| 篇 | 判据 |
|---|---|
| 01 读懂 | 先搜报错，再查登记表；构建可选 |
| 02 找到 | 先查是不是修好了，再查有没有人在做 |
| 03 做出 | diff、描述、测试、CI 各答一个问题 |
| 04 真实 PR | 数据是正常成本；等待靠点名问和早 rebase 缩短 |
| 05 换项目 | 七个问题，每个答案有出处和日期 |

---

## 下一步

- **被贡献的工程**：《PyTorch 深度实践》、《大模型推理系统揭秘》
- **工具链**：《C++ 在 AI-Infra》的工具链三篇、《ML 编译器内部：编译器开发者的工作台》
- **其他项目**：NCCL、Megatron-LM、FlashAttention、Triton，用七个问题自己查一遍
- 原文总纲：`/contributing-to-ai-infra-open-source.html`；通关自测在系列总结
