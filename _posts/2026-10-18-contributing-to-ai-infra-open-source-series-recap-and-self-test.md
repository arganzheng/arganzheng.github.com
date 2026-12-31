---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（06）：系列总结与通关自测"
subtitle: "Contributing to AI-Infra Open Source: Series Recap and Final Self-Test"
tags: [Open Source, PyTorch, vLLM, SGLang, AI, AI-Infra]
catalog: true
date: 2026-10-18 20:00:00
updated: 2026-12-31
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、SGLang v1.0.1、PyTorch v2.16.0 发布于本文日期之后。

五篇正文回答了一个问题：**面对一个百万行的开源项目，如何找到切入点、做出一个能被合入的改动**。[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)讲怎么读：从报错、符号、issue 出发，有目标地检索。[《找到切入点》](/finding-your-entry-point-in-open-source.html)讲怎么选：去读 maintainer 已经写出的需求，动手前查重。[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)讲怎么交：每条规则都对应 reviewer 十分钟里的一个问题。[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)把规则放到两条真实的时间线上，看时间花在哪里。[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)换一个项目，把规则从头查一遍。

本文不讲新内容，做三件事：把五篇压成一张表与五段回顾；梳理贯穿全系列的几条线；给一套通关自测，有判断与计算、跨篇综合和面试题。各篇末尾的自测检验一篇读懂了没有，这里检验五篇能不能连起来用。版本是 PyTorch v2.16.0、vLLM v0.35.0、SGLang v1.0.1，GitHub 上的数字查询于 2026-12-30。

> **读完这五篇，你应该能回答哪些问题？[^q0] 哪些数字与结论必须能脱口而出？[^q1] 怎么判断自己是「读过」还是「掌握」了？[^q2]**

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：开源贡献系列全景：读懂、找到、做出，用两个真实 PR 对账，再换一个项目
flowchart TB
    C1["<b>01 读懂一个百万行的代码库</b><br/>• 先搜报错，再沿登记表追到函数<br/>• 找不到定义：生成代码，或断在进程边界<br/>• 测试是规格，历史是注释"]
    C2["<b>02 找到切入点</b><br/>• 标签、RFC、roadmap 是写明的需求<br/>• CI 失败、回归、文档、补测试是没写明的需求<br/>• 先查是不是修好了，再查有没有人在做"]
    C3["<b>03 做出一个能被合入的改动</b><br/>• diff、描述、测试、CI 各答 reviewer 一个问题<br/>• CI 由谁放行，批准由谁说了算<br/>• 合入之后进哪个版本"]
    C4["<b>04 两个真实 PR 的完整走读</b><br/>• PyTorch #185344：时间在数据和验证<br/>• vLLM #47272：时间在等待<br/>• 哪些做法靠写权限，哪些人人能做"]
    C5["<b>05 读懂一个新项目的贡献规则</b><br/>• 带七个问题去查 SGLang<br/>• 文字与实际不一致时的判断顺序<br/>• 一页规则卡"]
    C1 -->|"能定位到函数，才判断得出一个题做不做得了"| C2
    C2 -->|"选定的题，决定 diff 多大、要不要先讨论"| C3
    C3 -->|"规则放到时间线上验证"| C4
    C3 -->|"规则变成七个问题，换个项目再查"| C5
    C4 -->|"看真实的 PR，也是核对规则的办法"| C5
    classDef read fill:#e3f2fd,stroke:#1565c0;
    classDef make fill:#fff3e0,stroke:#b45309;
    classDef case fill:#f3e5f5,stroke:#7b1fa2;
    classDef move fill:#e8f5e9,stroke:#2e7d32;
    class C1,C2 read;
    class C3 make;
    class C4 case;
    class C5 move;
```

图里的箭头是依赖：箭头起点的结论，是终点那一篇的前提。

## 一、总览：系列回答的问题与主线

系列的一句话主张是：**maintainer 的 review 时间是项目最稀缺的资源，所有规则都是为了保护它。细节会变，这条逻辑不变，理解了它，规则变了也能自己推出新的做法。**

| 篇 | 回答的问题 | 一句话结论 | 必记的数字与判据 |
|---|---|---|---|
| [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) | 给你一个陌生的百万行仓库和一个报错，两小时内能定位到一个函数吗？靠什么？ | 能，靠有目标的检索。先确认问题还在，再搜报错、查登记表、读测试和历史；构建可选 | PyTorch 的登记表是 `native_functions.yaml` 与 `REGISTER_DISPATCH`，vLLM 是 `pyproject.toml` 与 `csrc/torch_bindings.cpp`<br/>案例结论：已在 v2.10.0 修复，不用做 |
| [《找到切入点》](/finding-your-entry-point-in-open-source.html) | maintainer 最希望有人来做哪一类工作？怎样判断选的题不会一周后被关？ | 他们已决定要做、写清了要什么、自己没时间做的事。动手前先查是否已修好，再查有没有人在做 | PyTorch 五个状态标签，`actionable` 才发 PR<br/>最新 60 个 `actionable` 全有 PR，`needs reproduction` 55 个空着<br/>vLLM：RFC 线 500 行、最多 6 个 open PR |
| [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) | reviewer 的十分钟里要确认什么？diff、描述、测试、CI 各答哪个问题？ | 四件事：改了什么且只改这一件、为什么改怎么验证、怎么证明对、有没有弄坏别的 | PyTorch 1500 行上限；关联 issue 或写明支持的 maintainer<br/>vLLM 每次 push 后要重新 `/ci run`<br/>同一条 merge rule 要匹配全部文件并有对的批准人 |
| [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) | 两个小 PR，时间花在哪里？哪些可省？ | 都不在写代码。PyTorch 那个在数据，是正常成本；vLLM 那个在等待，作者能做的是早点名、早 rebase | #185344：3792 个点、PR 开 5 天、进 v2.13.0<br/>#47272：PR 开 49 天 18 小时，等 review 约 40 天、等 rebase 约 9 天、进 v0.29.0 |
| [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) | 给没贡献过的项目提 PR，先查清哪几件事？文字和实际不一样听谁的？ | 七个问题，每个都找到出处。先满足机器检查，再看最近的外部 PR，再看 `main` 上较新的文字，最后问人 | SGLang：`run-ci` 标签加最新 commit 的批准，CI 才跑<br/>`gh api repos/<仓库>/rules/branches/main` 查合入条件 |

Table: 五篇的核心问题、结论与必记判据

| 章 | 内容 |
|---|---|
| 二 | 逐篇回顾：结论、必记、常见误解 |
| 三 | 贯穿全系列的五条线：reviewer 的时间、每个结论一条命令、三个项目的差别、贡献日志的五页、每样东西能用多久 |
| 四 | 常见误区表 |
| 五 | 通关自测：A 判断与计算 10 题、B 跨篇综合 6 题、C 面试题 8 题、D 掌握判据 |
| 六 | 下一步 |

Table: 本文的章节安排

## 二、逐篇回顾

### 1. 读懂一个百万行的代码库

**结论**：靠有目标的检索，不靠通读。先看 issue 状态、搜已有的 PR、在最新版复现，确认问题还在；再从报错里的固定文字直接搜到函数，搜不到就从名字出发找登记表。PyTorch 是 `native_functions.yaml` 的 `dispatch:`，再经 `REGISTER_DISPATCH` 到 `cpu/`、`cuda/` 下的 kernel；vLLM 是 `pyproject.toml` 的 `[project.scripts]` 与 `csrc/torch_bindings.cpp`。

**必记**：

- **搜索会在哪里断**：PyTorch 断在构建时由 `torchgen` 生成的代码，回到 yaml 或 `.pyi.in`；vLLM 断在 API server 与引擎之间的进程边界，搜消息类型。
- **构建**：PyTorch 只改 Python 用 `tools/nightly.py checkout`；vLLM 用 `VLLM_USE_PRECOMPILED=1 uv pip install -e .`。第一次定位不需要构建。
- **测试**：PyTorch 是 `TestCase`、`instantiate_device_type_tests`、OpInfo 三件套；CI 里的测试名去掉设备与 dtype 后缀，才能在源码里搜到。
- **历史**：PyTorch 的 commit 正文带 PR 描述；vLLM 的只有签名，要用 `gh pr view` 看原因。修复进了哪个版本，用 `git tag --contains` 查。

**常见误解**：「头文件不存在，说明仓库不完整」。`ATen/ops/logaddexp_native.h` 在源码树里确实没有，它是构建时生成的，回 yaml 读更快。

### 2. 找到切入点——从 issue、RFC 到性能回归

**结论**：很多失败的贡献不是做错了，是选错了：撞车、没先讨论、项目不要、自己做不完。PyTorch 的 issue 有五个状态标签：`needs reproduction`、`needs research`、`needs design`、`actionable`、`won't fix`，没有写权限的人到 `actionable` 才发 PR，因为打标的 maintainer 承诺会 review。vLLM 没有状态机，看 `help wanted` 和 Job Board。标签之外，CI 失败、性能回归、成体系的文档批次、补测试、复现、测量，同样需要人做。

**必记**：

- **查重的顺序**：先搜已合入的 PR 并看 main 上的源码，确认没修好；再跑三条 `gh` 命令查 open 的 PR。查重结论只在当天有效，每次推送前重查。
- **空位在哪里**：抽样最新 60 个 issue，`actionable` 一个空位都没有，`needs reproduction` 空着 55 个。最稳的第一次贡献，是把一个 `needs reproduction` 推进到 `actionable`。
- **RFC 门槛**：vLLM 是超过 500 行的架构改动，不算 kernel、数据、配置、测试；PyTorch 走 `pytorch/rfcs` 仓库。真正的标准是有没有需要 maintainer 拍板的设计决策。
- **两条限制**：vLLM 每人最多 6 个 open PR；PyTorch 带 `agents-banned` 的 issue 不能用 agent 修。

**常见误解**：「issue 还 open 就是没人在做」。#191394 前后有 24 个 PR 修同一处，合入的是最早那个。「没有 open PR 就是空位」也不对：#183036 的修复早已合入，只是没有链到 issue，它空开了四个月。

### 3. 做出一个能被合入的改动

**结论**：从改动到合入的十几道关卡，都是为了让 reviewer 的十分钟够用。diff 回答改了什么、是不是只改了一件；描述回答为什么改、怎么验证的；测试回答怎么证明对、怎么防回归；CI 回答有没有弄坏别的。

**必记**：

- **PyTorch**：
  - 超过 1500 行 CI 失败；关联 `actionable` issue 或写明支持的 maintainer，否则自动关闭；Summary 只许人写。
  - 首次贡献的 workflow 要等人批准；先过自动 review，标签变成 `ready for review` 才轮到人看；等 reviewer 超过一周可以提醒。
  - 作者评论 `@pytorchbot merge`，机器人查全局暂停、批准人、标签、必过的 check；60 天没更新标 `Stale`，再过 30 天关闭。
- **vLLM**：
  - 描述是 Motivation / Modifications / Result；标题以方括号标签开头；每个 commit 带 `Signed-off-by`。
  - 新人的 pre-commit 要 `verified` / `ready` 标签或 4 个已合入的 PR；测试要 reviewer 放行，之后每次 push 自己重发 `/ci run`，分支不能落后。
  - 7 天没人看可以提醒；四个 check 加一个批准，由 committer 合入；90 天没更新标 `stale`，再过 30 天关闭。
- **测试**：修复前失败、修复后通过，两份输出都贴。
- **进版本**：发布分支切出以后只收修复，不收新功能。

**常见误解**：「批准了就能合」。PyTorch 要求同一条规则既匹配改动的全部文件，又有它名单里的人批准，两条规则不能拼起来用。「检查页没有红就是通过」也不对，灰色是没跑。

### 4. 两个真实 PR 的完整走读——PyTorch 与 vLLM

**结论**：按起点、阅读、diff、测试与数据、CI、review、合入之后七个阶段走读，每阶段一条命令取证，时间戳排成时间线，就能看出谁在等谁。PyTorch #185344 改 LU 分解选库的规则，作者有写权限；vLLM #47272 让启动检查少算一个保留的 block，作者第一次给 vLLM 提 PR。

**必记**：

- **#185344**：+104 −0；3792 个采样点选对 97.5%，选错最多慢 1.81 倍；开 PR 前 27 天推断在采数据；PR 开 5 天 6 小时，约 4 天在补测；三条行内意见都关于注释；`merge -i` 合入，进 v2.13.0。
- **#47272**：+109 −16；PR 开 49 天 18 小时，等 review 约 40 天，等作者 rebase 约 9 天；第一轮 CI 的 6 个失败都是自己引入的；没赶上 v0.28.0，进 v0.29.0。
- **查已合入的 PR**：PyTorch 搜 `label:Merged`，vLLM 搜 `is:merged`。
- **靠写权限的**：接没有 `actionable` 的 issue、打 `ciflow` 标签直接起 CI、`merge -i`、第一次 `/ci run`。新人各有替代做法，核心是说明情况，请有权限的人代劳。

**常见误解**：「合入了就在最新版里」。#47272 合入六天后 v0.28.0 发布，里面没有它，发布分支三天前就切出去了。

### 5. 读懂一个新项目的贡献规则——以 SGLang 为例

**结论**：具体规则换个项目就失效，能带走的是七个问题：要不要先讨论、测试要什么、本地跑什么、PR 怎么写、谁能触发 CI、谁批准谁合入、AI 怎么用。写给人看的文件说明意图，workflow 和分支规则决定结果。

**必记**：

- **找规则文件**：`git ls-files` 按文件名列一遍，再看 `.claude/rules/` 和 `.github/workflows/`。GitHub 自动指向的 `docs/CONTRIBUTING.md` 在 SGLang 是没改过的模板。
- **SGLang 的 CI**：要有 `run-ci` 标签，还要最新的 commit 被批准；每推一次，批准作废一次。
- **标题**：`[Type] scope: title`，由 CI 检查。
- **判断顺序**：机器检查的条件 → 最近合入的外部 PR → `main` 上较新的文字 → 问人。
- **45 个首次贡献的 PR**：从开 PR 到合入中位数 21 天，放行 CI 之后中位数 1.4 天，时间几乎都花在等第一个人。

**常见误解**：「按贡献指南做就不会错」。指南让补测试，45 个 PR 里却有 10 个被 maintainer 删减了测试，几小时后规则文字也改成了默认不加。读规则要读当天的 `main`。

## 三、贯穿全系列的几条线

### 1. reviewer 的时间是最稀缺的资源

这条逻辑由总纲提出，各篇各展开一面：

- **读懂**：查出「已在 v2.10.0 修复」，省掉的是让 reviewer 再关一个重复 PR。
- **选题**：已有十几个 PR 的 issue、没有 RFC 的千行改动、只改一个字母的 PR，都要走完 CI 和 review，收益却很小。所以两个项目都把「想要什么」写成标签，把「不要什么」写成条文。
- **提交**：标题、描述、CI、diff、测试、数据、风险，对应 reviewer 十分钟里的七个问题，任何一格空着，PR 就多等一轮。PyTorch 更进一步，让自动 review 先过一遍。
- **对账**：vLLM 那个 PR 47 天没有 maintainer 评论，作者一次也没有点名问过。文档写的天数是预期，个案要靠自己推进。
- **换项目**：SGLang 的 45 个 PR 里，有人接手之后一两天就合入了，慢在等第一个人。

### 2. 每个结论一条命令：从 rg 到 gh api

| 要回答的问题 | 命令 | 讲在哪里 |
|---|---|---|
| 这句报错从哪来、这个名字在哪实现 | `rg -F`、`git log -S`、`git blame -w -C` | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| 是不是修好了、有没有人在做 | `gh pr list --search`、`gh issue view --comments` | [《找到切入点》](/finding-your-entry-point-in-open-source.html) |
| 本地能不能过、CI 红在哪里 | `spin fixlint`、`pre-commit run`、`gh pr checks`、`ci-fetch-log.sh` | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| 时间花在哪、进了哪个版本 | `gh api …/events`、`git tag --contains`、`git merge-base --is-ancestor` | [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| 这个项目的规则是什么 | `git ls-files`、`gh api repos/<仓库>/rules/branches/main` | [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |

Table: 各环节的问题与取答案的命令

每个结论都要有一条能重复执行的命令作出处。[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)的两小时定位流程，和[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)的七阶段走读，是同一种方法的两个方向：一个从报错追到代码，一个从 PR 追到时间线。

### 3. 三个项目的差别：CI 由谁放行

| 环节 | PyTorch | vLLM | SGLang |
|---|---|---|---|
| 需求写在哪里 | 五个状态标签，写在 `CONTRIBUTING.md` | `help wanted`、Job Board、roadmap issue | 通用指南没有写，先开 issue 问模块负责人 |
| CI 放行 | 推送自动跑，首次贡献等批准 | 人放行一次，之后作者自己发 `/ci run` | 每个 commit 都要人批准 |
| 谁先看 | 自动 review，再到人 | 人 | 人 |
| 谁合入 | 作者发命令，机器人执行 | committer | 有写权限的人，常由批准者合入 |
| 信息放在哪里 | 标签和结构化的字段，commit 正文带描述全文 | 描述正文，commit 只有签名 | 描述正文，标题格式由 CI 检查 |

Table: 三个项目的贡献流程差别

这些差别决定推送的习惯：在 PyTorch 上可以多推几次看结果；在 vLLM 上攒齐一轮意见再推，推完重发命令；在 SGLang 上应当在本地改好再推。遇到新项目，先问第五个问题「谁能触发 CI」，它最能说明这个项目怎样运作。

### 4. 贡献日志：五页证据链

系列的练手项目是一份 Markdown 日志，每篇新增一页：

1. [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)：**项目地图**，写目录职责、构建命令、测试入口、常用搜索、追过的符号路径。
2. [《找到切入点》](/finding-your-entry-point-in-open-source.html)：**切入点清单**，写候选的来源、查重结果与日期、规模、是否先讨论、结论，过一两个月回填「后来怎样」。
3. [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)：**PR 草稿与往返记录**，写 diff 摘要、测试、benchmark、描述初稿、每次 CI 的归因、每轮意见是改、争还是问。
4. [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)：**复盘**，按七个阶段重述自己的 PR，写时间去了哪、下次省什么。合入当天就写。
5. [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)：**规则卡**，写七个问题的答案、出处、有没有机器检查。

五页有同一条要求：每一项都有出处，并且带日期。走读只能算出 GitHub 上留下痕迹的时间；作者开 PR 之前在做什么、提交前跑过哪些测试，只有自己的日志记得。

### 5. 每样东西能用多久

一次贡献里查到的、写下的、交出的东西，有效期差得很远。把各篇出现过的放在一起，按有效期分四档，另有一类从来不留痕：

| 有效期 | 东西 | 过期的样子，或谁会再用到它 | 出处 |
|---|---|---|---|
| **当场作废**（到下一次构建、推送或合入为止） | 生成代码（`ATen/ops/*.h`、`.pyi`） | 只活一次构建，源码树里没有 | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| ^^ | 本地 lint 与测试的输出 | 下一次 rebase 就不算数 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| ^^ | CI 的红绿 | 到下一次推送为止；vLLM 的新 commit 不自动重跑 | ^^ |
| ^^ | `ciflow/*`、`ready`、`verified` 标签 | 合入即失效 | ^^ |
| ^^ | SGLang 的 CI 批准 | 只对那一个 commit 有效 | [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |
| **几天到几周** | open PR 数、查重结论「没人在做」 | 当天就可能变；#48724 的「不重复」声明一个月后不成立 | [《找到切入点》](/finding-your-entry-point-in-open-source.html)、[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| ^^ | CI 看板上的一条失败 | 别人修了；或 `DISABLED` issue 关掉又重开 | [《找到切入点》](/finding-your-entry-point-in-open-source.html) |
| ^^ | maintainer 最后一条评论 | 几周；三个月前的「欢迎 PR」已经是减分项 | ^^ |
| ^^ | RFC 的意见期 | 通常至少一周，没过就动手等于跳过讨论 | ^^ |
| ^^ | stale 倒计时 | PyTorch 60 + 30 天，vLLM 90 + 30 天；#35541 就在修复 PR 还开着时被关掉 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| ^^ | 标签数、文件数这类规模数字 | 每天变；记量级，不记数字 | [《找到切入点》](/finding-your-entry-point-in-open-source.html) |
| **几个月到按版本** | `actionable`、`help wanted` | 几个月；它是某位 maintainer 的承诺，也可能被摘掉 | ^^ |
| ^^ | roadmap 里没打勾的一项 | 一个发布周期；做完了也可能没人去打勾 | ^^ |
| ^^ | 构建命令、登记表到实现的那条链 | 按版本；vLLM 的 `kv_cache_utils.py` 就在两个版本之间拆出了 `kv_cache_planning.py` | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| ^^ | 贡献规则与 AI 政策 | 按版本，有时一周之内就变；以当天的 `main` 为准 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |
| ^^ | 文档写着、仓库里却没有的标签（`rfc-required`、`action-required`） | 可能从来没有生效；以仓库的标签列表为准 | [《找到切入点》](/finding-your-entry-point-in-open-source.html)、[《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| ^^ | 发布节奏、目录分层 | 按年；`c10/` → `aten/` → `torch/csrc/` → `torch/` 是最稳的 | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| **永久** | 代码 | 下一个读这段代码的人会 `git blame` 到你 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| ^^ | 测试 | 这个函数以后的规格，也是别人弄坏它时报警的那一行 | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)讲怎么读，[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)讲怎么写 |
| ^^ | commit message | 读历史的人先看到它；PyTorch 正文带描述全文，vLLM 只有签名 | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| ^^ | PR 描述与 benchmark 数字 | 顺着链接回来的人会读；数字不会有人替你重跑 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| ^^ | review 对话 | 学这个项目在意什么的第一手材料 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| ^^ | `release notes:` / `topic: not user facing` 标签 | 合入时是硬条件，发布时用来生成 release note | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) |
| ^^ | CLA 与 DCO 签名 | CLA 签一次一直有效；DCO 跟着每个 commit 留下 | ^^ |
| ^^ | 进了哪个版本 | `git tag --contains` 查得到；合入不等于进了最新版 | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)、[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| **从来不留痕** | 读过没改的文件、force-push 覆盖掉的版本、提交前跑过哪些测试、开 PR 之前的 27 天与 63 天 | GitHub 上查不到，几周后自己也记不清；写进贡献日志才留得下来 | [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |

Table: 一次贡献会碰到的东西，按有效期归档

**说明**：

1. **很多麻烦来自把有效期弄错**。把当场作废的当成永久：第一次查到的「没有 open PR」、第一次跑绿的 CI，可能在你写代码的那几天里就失效了。把永久的当成一次性：#185344 的三条行内意见，说的都是注释里的数字、显卡型号和 AI 署名，因为注释会一直留在代码里。
2. **会被以后的人读到的只有四样**：代码、测试、commit message，以及顺着链接找回的 PR 描述。[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)教你读的就是这四样，[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)要求你写准的也是这四样。
3. **标签、CI 的红绿、本地输出是通行证**：只在 review 那几天有用，但缺一样就多等一轮。
4. **过期最快的，恰好最容易被当成常识记住**。所以日志里记能重新执行的命令和查询日期，不只记当时的输出。

> [!NOTE] Java 经验参照：fixVersion 与「改动进了哪个版本」
>
> 在 Maven 世界里，JIRA 的 fixVersion 字段直接写着修复进了哪个版本，Maven Central 上的构件发布后不可变，查一次就够。GitHub 上没有这个字段。issue 关闭、PR 显示 merged，都不表示改动进了某个发布版本：两个项目都会提前切出发布分支，切出之后只收修复。
>
> 所以这个问题要用 `git tag --contains <sha>` 回答，而且要在完整克隆里跑，浅克隆列不全。对得上的是不可变这一点：合入 main 的 commit 和发布的 tag 都不会再改，所以 commit message 值得一次写准。

## 四、常见误区

| 误区 | 为什么错 | 正确的说法 | 出处 |
|---|---|---|---|
| `rg` 找不到定义、头文件不存在，说明仓库不完整 | `ATen/ops/*.h` 与 `.pyi` 由 `torchgen` 在构建时生成；vLLM 的 `torch.ops._C.<op>` 在 `.so` 里 | 回到 `native_functions.yaml`、`.pyi.in`、`csrc/torch_bindings.cpp` | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) |
| issue 还 open，就是没修、没人在做 | #183036 早已修好却空开四个月；#191394 前后有 24 个 PR | 先查已合入的修复，再查 open 的 PR | [《找到切入点》](/finding-your-entry-point-in-open-source.html) |
| `good first issue` 是最挤的，`actionable` 才有位置 | 抽样正好相反：最新 60 个 `actionable` 全有 PR | 从 `needs reproduction` 做起，把它推进到 `actionable` | ^^ |
| 代码写得多就要 RFC，写得少就不用 | 标准是有没有需要 maintainer 拍板的设计决策；500 行不含 kernel、数据、配置、测试 | 800 行纯 kernel 优化可以不走 RFC，200 行引入新公开接口的应该先讨论 | ^^ |
| typo PR 是最安全的第一个 PR | vLLM 明文不收；PyTorch 没有关联 issue 会被自动关闭 | 做成有范围、有依据、说得出怎样找全的批次 | ^^ |
| CI 是灰的，等它自己跑就行 | vLLM 要人放行；PyTorch 首次贡献要等批准；SGLang 每个 commit 都要批准 | 灰色是没跑。查清谁能放行，去找那个人 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |
| 失败的测试看着和改动无关，就是别人的问题 | #47272 的 6 个失败看着无关，全是自己引入的 | 先看 main 上红不红，再看调用链有没有经过这次 diff | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| 有人批准了就能合 | PyTorch 要同一条规则匹配全部文件并有对的批准人；SGLang 要 Codeowner | 查 `merge_rules.yaml`、`CODEOWNERS` 和分支规则 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)、[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |
| review 是在检查算法对不对 | #185344 的三条行内意见全是注释与来源 | 提交前用描述里的数字校对一遍代码注释 | [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) |
| 合入了就在最新版里 | #47272 合入六天后 v0.28.0 发布，却不含它 | `git tag --contains <sha>` | ^^ |
| 贡献指南怎么写就怎么做 | 文字可能落后于做法；SGLang 的测试规则一周内变了 | 读当天的 `main`，再拿最近合入的外部 PR 核对 | [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) |

Table: 常见误区与正确说法

## 五、通关自测

### A. 判断与计算（10 题）

1. 一个 PyTorch PR 共改 1900 行，其中 500 行来自 `.gitattributes` 标为 `linguist-generated=true` 的文件。`pr-sanity-checks` 会不会拦下它？

   <details markdown="1"><summary>答案</summary>

   不会。脚本统计增加和删除的行数之和，不算生成文件：1900 − 500 = 1400，没有超过 1500。但 1400 行 reviewer 十分钟读不完，仍应考虑拆开。

   </details>

2. 一个 vLLM PR 改了 900 行 CUDA kernel、300 行测试、120 行调度器代码。按规则需要先开 RFC 吗？

   <details markdown="1"><summary>答案</summary>

   不需要。500 行的门槛不计 kernel、数据、配置和测试，计入的只有 120 行调度器代码。但如果这 120 行引入了需要 maintainer 拍板的设计，仍应先在 issue 里说一声。

   </details>

3. 一位贡献者在 vLLM 已有 3 个合入的 PR，新开的 PR 没有任何标签。pre-commit 会在 CI 上跑吗？要让它跑，影响最小的标签是哪个？

   <details markdown="1"><summary>答案</summary>

   不会。要有 `verified`、`ready`、`ready-run-all-tests` 之一，或者至少 4 个已合入的 PR。影响最小的是 `verified`：只放行 pre-commit，不触发其他测试。

   </details>

4. vLLM PR 的作者在自己的 PR 下评论 `/ci run`。PR 已有 `ready` 标签，但仍是 draft。CI 会跑吗？

   <details markdown="1"><summary>答案</summary>

   不会。作者自己发命令时，draft 直接拒绝，还没轮到看 `ready`。先转成正式的 PR，再发一次。

   </details>

5. 一个 PyTorch PR 只改了 `torch/distributed/checkpoint/` 下的文件，标签齐全，必过的 check 全绿，批准它的是 "Linear Algebra" 规则里的 IvanYashchuk。`@pytorchbot merge` 会成功吗？换成同一条规则里的 lezcano 呢？

   <details markdown="1"><summary>答案</summary>

   前者失败。能匹配这些文件的是 DCP 一类的分布式规则和几条 `'*'` 兜底规则，IvanYashchuk 都不在名单里。后者成功：lezcano 同时在兜底规则 Core Reviewers 里，他的批准对任何文件都有效。

   </details>

6. PyTorch 2.15 在 10 月 5 日切发布分支、10 月底发布，2.16 在 11 月 30 日切、12 月中旬发布。一个新功能在 10 月 20 日合入 main，最早进哪个版本？换成一个回归修复呢？

   <details markdown="1"><summary>答案</summary>

   新功能进 2.16：2.15 的分支已经切出，之后不收新功能。回归修复合入 main 以后可以提名 cherry-pick（`@pytorchbot cherry-pick --onto release/2.15 -c regression`），2.15.0 那时还没发布，有机会赶上。

   </details>

7. vLLM issue #35541 最后一次有人说话是 2026-03-31。按 90 + 30 天的规则，它大约哪天被标 `stale`、哪天被关闭？这件事提醒 PR 作者什么？

   <details markdown="1"><summary>答案</summary>

   03-31 加 90 天是 06-29，再加 30 天是 07-29；实际是 06-29 标记、07-30 关闭。修复它的 #47272 那时已经开了一个月。PR 开着的时候，关联的 issue 也要看一眼，留条评论就能避免它被自动关闭。

   </details>

8. CI 日志里失败的测试是 `TestLinalgCUDA.test_linalg_lu_family_cuda_float64`。去源码里搜哪个类名、哪个方法名？为什么？

   <details markdown="1"><summary>答案</summary>

   类 `TestLinalg`，方法 `test_linalg_lu_family`。`instantiate_device_type_tests` 按设备把一个测试类生成多份，并给类名和方法名加上设备、dtype 后缀，源码里没有带后缀的名字。

   </details>

9. SGLang 的必过项是标题检查、lint 和 `pr-test-finish`。一个外部 PR 昨天三项全绿，今天按意见推了一个 commit，`pr-test-finish` 变红了，日志里没有任何测试失败。发生了什么？

   <details markdown="1"><summary>答案</summary>

   测试没有跑。CI 批准只对那一个 commit 有效，新 commit 没有批准，测试被跳过，汇总任务就失败了。请 maintainer 发 `/approve-ci`。

   </details>

10. 一个 vLLM PR 有 5 个 commit，第 3 个漏了签名。DCO 检查会怎样？怎么补？PyTorch 的 CLA 遇到类似情况呢？

    <details markdown="1"><summary>答案</summary>

    DCO 变红，合不进去。运行 `git rebase --signoff upstream/main`，给每个 commit 补上一行，再 force push。CLA 签的是一份协议，补签之后已有的 commit 不用改。

    </details>

### B. 跨篇综合（6 题）

1. 你在 PyTorch 看到一个 issue：「`torch.X` 在 complex64 上 CPU 与 CUDA 结果不一致」，标签是 `needs reproduction`、`module: linear algebra`。从看到它到决定下一步，你会做哪几件事？各用哪一篇的方法？

   <details markdown="1"><summary>答案</summary>

   先按[《找到切入点》](/finding-your-entry-point-in-open-source.html)查是不是已经修好：搜已合入的 PR，在最新版上复现。再按[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)定位：从 `native_functions.yaml` 的 `dispatch:` 追到 `cuda/` 下的 kernel，读 OpInfo 和测试里有没有跳过 complex64。

   `needs reproduction` 还不能发 PR。把复现写成 `TestCase` 风格的最小测试，连同 commit、命令、输出贴进 issue，请 maintainer 改成 `actionable`。真要修时按[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)，测试用 `instantiate_device_type_tests` 写成设备无关。

   </details>

2. 你打算优化 vLLM `csrc/` 下的一个 kernel。从读代码到合入，前三篇各决定哪些步骤？CI 上要多留意什么？

   <details markdown="1"><summary>答案</summary>

   **读**：从 `csrc/torch_bindings.cpp` 找到注册，用 `cmake --preset release` 增量编译。**选**：查重，确认手上的卡能测出差别。**交**：kernel 不计入 500 行；正确性用 `torch.library.opcheck` 加现有的 pytest，性能脚本放 `benchmarks/kernels/`，Result 里写基线、硬件、形状、命令，变慢的情况也写。

   CI 按 `source_file_dependencies` 选任务，改 `csrc/` 会命中很多 step，并触发全部 AMD 任务，所以要跑更久，而且要 reviewer 放行。

   </details>

3. 用户问你：「修复合进 vLLM main 了，什么时候能 `pip install` 到？」你怎么回答？换成 PyTorch 呢？

   <details markdown="1"><summary>答案</summary>

   先查它在不在已发布的版本里：`git tag --contains <sha>`，或用 `git merge-base --is-ancestor` 对某个 tag 核对。不在，就看下一版的发布分支切了没有。

   vLLM 约两周一版，文档写发布前 1–2 天切分支，实际常常更早：v0.28.0 早 9 天，v0.35.0 早 7 天左右。PyTorch 约两个月一版，提前约三周切分支。所以不能只按合入日期推算：#47272 比 v0.28.0 早 6 天合入，却进了 v0.29.0。

   </details>

4. PyTorch #185344 的 issue 没有 `actionable` 标签却合入了，而规则说没有 `actionable` 的 PR 会被自动关闭。两者矛盾吗？新人遇到同样的 issue 该怎么办？

   <details markdown="1"><summary>答案</summary>

   不矛盾。前置条件满足一条就行：关联 `actionable` 的 issue、作者有写权限、或者写明事先同意的 maintainer。#185344 的作者有写权限。新人先在 issue 里说明想做什么、怎样验证，请 maintainer 打标签；对方在讨论里同意了，就在描述里写 `Supported by @…`。

   </details>

5. #185344 有两个 docs 任务失败，#47272 有六个测试任务失败。分别是谁的问题？依据是什么？各怎么处理的？

   <details markdown="1"><summary>答案</summary>

   #185344：退出码 127 是命令找不到，PR 只改一个 `.cpp`，很可能无关；但重跑仍失败、main 上是绿的，所以没法证实。作者有写权限，用 `merge -i` 忽略；新人要把证据写成评论，请 reviewer 代发。

   #47272：三个测试各在两种硬件上失败，都把 KV cache 配在新检查拒绝的边界上，调用链经过这次改动，是自己的问题。改测试的配置，再发 `/ci run`。

   </details>

6. 你在 PyTorch 和 vLLM 都合入过 PR，现在要给 SGLang 修一个真实的 bug。动手前后，哪些做法照旧，哪些要重新查？

   <details markdown="1"><summary>答案</summary>

   **照旧**：定位方法、查重顺序、一个 PR 一件事、修复前后两份输出、每条意见都回应。

   **重新查**：七个问题的答案。标题要改成 `[Fix] scope: …`；测试先看当天 `main` 的规则，真实 bug 的回归用例加在已有文件里；改动在本地攒齐再推，因为每个 commit 都要重新批准 CI；描述里写明哪个测试文件覆盖了改动，方便 maintainer 只跑那一个。

   </details>

### C. 面试题（8 题）

1. 给你一个从未接触过的百万行仓库和一个报错，两小时内怎么定位到要改的函数？以 PyTorch 为例说一遍。

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先确认问题还在：issue 状态、已有的 PR、最新版复现；(2) 用报错里的固定文字 `rg -F`，常常直接到函数；(3) 搜不到就从名字找登记表，`native_functions.yaml` 的 `dispatch:` → `native/*.cpp` → `REGISTER_DISPATCH` → `cuda/` 下的 kernel；(4) 遇到不存在的头文件，知道是 `torchgen` 生成的，回 yaml；(5) 读测试和 OpInfo 当规格，用历史看为什么这样写、是不是修过；(6) 构建可选。
   **追问方向**：vLLM 怎么追（命令入口 → API server → ZMQ → EngineCore）；搜索断在进程边界怎么办；什么时候必须构建。
   **好答案与一般答案的区别**：一般答案说「用 grep 和 IDE 跳转」；好答案先确认要不要修，再说出登记表和搜索会断在哪里。

   </details>

2. 你要在 PyTorch 或 vLLM 做第一次贡献，怎么挑 issue？怎么判断它一周后不会被关？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 读「想要什么」：PyTorch 的 `actionable` 是 review 承诺，vLLM 看 `help wanted` 和 Job Board；(2) 读「不要什么」：单个 typo、没有 RFC 的大改、`needs research` 的 issue；(3) 先查是否已修好，再跑三条查重命令；(4) 估规模、RFC 门槛和硬件；(5) 新的 `actionable` 几乎当天就有 PR，空位多的是 `needs reproduction`，从复现做起；(6) 留一条带核对结果、定位和方案的评论，等回应。
   **追问方向**：五个状态各能做什么；什么改动要 RFC；为什么「没有 open PR」不等于有空位。
   **好答案与一般答案的区别**：一般答案说「找 good first issue」；好答案能说出哪个信号代表有人愿意 review，以及怎样验证它没过期。

   </details>

3. reviewer 打开你的 PR 只有十分钟，他会看什么？你的 PR 每一部分替他回答了什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 标题与标签：这是什么、该不该他看；(2) 描述：为什么改、讨论过吗；(3) CI：会不会弄坏别的；(4) diff：对不对，是不是只改一件事；(5) 测试：修复前失败、修复后通过；(6) benchmark：值不值，变慢的情况写了没有；(7) 兼容性、签名、AI 声明。
   **追问方向**：PyTorch 让自动 review 先答一部分，vLLM 靠描述正文，各有什么后果；意见分改、争、问，各怎么回。
   **好答案与一般答案的区别**：一般答案列「写清描述、加测试」；好答案把每一部分对应到 reviewer 的一个问题，并知道空一格的代价是多等一轮。

   </details>

4. PyTorch、vLLM、SGLang 的 CI 有什么本质差别？「没有红」在三边分别意味着什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) PyTorch 由事件触发，`pull` 和 `Lint` 每次推送都跑，首次贡献等批准，更重的靠 `ciflow/*`；(2) vLLM 由人放行，按改动的文件选任务，新 commit 不自动重跑；(3) SGLang 逐个 commit 批准；(4) 所以 PyTorch 的绿可能还没跑 trunk，另外两家的灰是没跑；(5) 红了先看 main。
   **追问方向**：为什么 vLLM 要求分支不落后；各自适合怎样的推送习惯；怎样查一个新项目的放行条件。
   **好答案与一般答案的区别**：一般答案说「一个用 GitHub Actions，一个用 Buildkite」；好答案说出由谁放行，以及它怎样影响新贡献者。

   </details>

5. 你用 AI 助手写了一个 PR，几个项目分别要求你怎么做？政策的边界在哪里？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) PyTorch 和 vLLM 都允许用 AI，都要求人读懂并能解释每一行，都不收全自动 agent 的 PR；(2) PyTorch：Summary 只许人写，AI 内容放 Agent details，issue 里不放 AI 写的方案，`agents-banned` 的 issue 不能用 agent；(3) vLLM：描述里写明不重复、测试命令与结果、评测结果、用了 AI 四项，commit 加署名，违规可能被封禁；(4) SGLang 的通用指南没有写，扩散方向只看质量；拿不准就写明；(5) 声明放描述，不放代码注释，#185344 就被要求删掉注释里的那句。
   **追问方向**：为什么 PyTorch 更管讨论里的文字，vLLM 更管琐碎的 PR。
   **好答案与一般答案的区别**：一般答案说「声明一下用了 AI」；好答案说得出各自防的是什么，以及哪几栏必须自己写。

   </details>

6. 你的 PR 三周没人理，或者被拒了，怎么办？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 先查是没人看，还是根本没到人那里：PyTorch 有没有变成 `ready for review`，vLLM 有没有冲突、lint 过没过；(2) 对照预期：PyTorch 等 reviewer 超过一周可以提醒，vLLM 是 7 天，点名问一位最近改过这个文件的人，不要泛泛地催；(3) 回头看选题：有没有动手的信号，有没有别人先做了；(4) 被拒分三类：方向不对就放弃，回到 issue；时机不对就保留分支等条件；做法不对才改了再提；(5) 放弃时记下这个模块的 maintainer 在意什么。
   **追问方向**：怎样识别方向性拒绝；同一件事别人先合了怎么办；stale 倒计时怎么处理。
   **好答案与一般答案的区别**：一般答案说「礼貌地催一下」；好答案先自查，再说清问谁、问什么。

   </details>

7. 你的团队维护一份 vLLM 内部 fork，每次升级都重新打补丁。怎么规划把改动推回上游？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 把补丁按「一件事」切开，每件先查重、查是否已修好；(2) 超过 500 行的架构改动先开 RFC，每人最多 6 个 open PR，决定并行度；(3) 每个 PR 按模板写，commit 带签名，本地先跑 `pre-commit`；(4) 时间按走读校准：主要是等 review 和处理冲突，指定一个人每周看一遍，冲突当天处理，7 天没人看就点名问；(5) 合入后用 `git tag --contains` 确认进了哪一版，再删内部补丁；(6) 与 roadmap 一致的先推，纯内部需求考虑做成插件。
   **追问方向**：怎么判断某个补丁上游不会要；接口变化怎样按弃用的三个阶段走。
   **好答案与一般答案的区别**：一般答案说「一个个提 PR」；好答案有顺序、有并行度、有时间预期，并知道哪些补丁不该推。

   </details>

8. 团队要开始给一个从没贡献过的项目提 PR，让你先摸清规则。你交出什么？

   <details markdown="1"><summary>答案</summary>

   **答案要点**：(1) 一页规则卡：七个问题的答案、出处、查询日期、有没有机器检查；(2) 找法：按文件名列出规则文件，再看 workflow、agent 规则、`CODEOWNERS`，用接口查分支规则；(3) 核对：挑几个最近合入的首次贡献 PR，看等了多久、谁放行 CI、maintainer 合入前改了什么；(4) 写明文字和实际不一致的地方，以及按什么顺序判断；(5) 给出推送习惯的建议。
   **追问方向**：接口查不到必过项说明什么；为什么要看首次贡献者的 PR，而不是熟人的。
   **好答案与一般答案的区别**：一般答案说「读一遍 CONTRIBUTING.md」；好答案知道那份文件可能是模板或已经过时，并拿实际合入的 PR 核对。

   </details>

### D. 掌握判据

| 水平 | 表现 |
|---|---|
| 读过 | 能说出五篇各讲什么；知道 `native_functions.yaml`、`actionable`、ghstack、`/ci run`、`ready`、DCO、`run-ci` 这些名词 |
| 掌握 | A 组不翻书能答出 8 题以上<br/>B 组能说出每题用了哪几篇的什么<br/>拿到一个陌生项目，能填出七个问题的规则卡，每行有出处<br/>能用七个阶段走读一个自己没参与的 PR |
| 能教人 | C 组每题能给出全部要点并预判追问<br/>能解释几个反直觉的结论为什么成立：构建可以不做、`actionable` 最挤、灰色不是绿、批准了仍合不进、合入了不一定在最新版 |

Table: 掌握程度的判据

通关标准：A 组至少 8 题、B 组至少 5 题、C 组每题能说出一半以上要点。没过的部分，回到第二章对应篇的「必记」，再回那篇正文。卡在 B 组，说明各篇读懂了但没连起来，重读第三章。

## 六、下一步

五篇讨论的是**如何参与**一个 AI-Infra 开源项目：阅读方法、选题方法、提交规范、协作规则。以下方向与它紧邻，但不在范围内：

- **任何一层的技术原理**：算子怎么分发、kernel 怎么写、调度器怎么工作、通信怎么走。[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)只讲到读懂那两个 diff 所需的程度。这些内容在 AI-Infra 各层的技术系列里，入口是[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)。
- **git 与 GitHub 的基本操作**：fork、branch、rebase、解决冲突、开 PR。本系列只讲这些操作在各项目里的特殊约定，如 `ghstack`、`Signed-off-by`。
- **开源许可、CLA/DCO 的法律含义**：只说明各项目要求什么，不讨论为什么。
- **成为 maintainer 之后的工作**：triage、release management、governance。PyTorch 的 `docs/source/community/governance.md` 描述了 module maintainer 与 core maintainer 的机制，本系列只把它当作「谁有权批准 PR」的背景。
- **其他项目的具体流程**：NCCL、Megatron-LM、FlashAttention、Triton 的规则以各自仓库的文档为准，用[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)的七个问题自己查一遍。
- **在地图上的位置**：本系列是[《AI-Infra 工程师学习地图》](/ai-infra-learning-roadmap.html)的第 19 个系列，任何阶段都可以读。还没决定走哪条线的读者，先看[《AI 全栈学习地图》](/ai-fullstack-learning-roadmap.html)。

回到总纲：[《AI-Infra 开源贡献指南（总纲）》](/contributing-to-ai-infra-open-source.html)。

[^q0]: 五个：给一个报错，能不能两小时定位到函数、靠什么；maintainer 最想要哪类工作、怎样判断选的题一周后不被关；reviewer 的十分钟要确认什么，diff、描述、测试、CI 各答哪个问题；小 PR 的时间花在哪，哪些可省，哪些是正常成本；换一个没贡献过的项目，要先查清哪几件事，文字和实际不一致时听谁的。详见[第二章](#二逐篇回顾)。
[^q1]: **读懂**：登记表是 `native_functions.yaml` / `REGISTER_DISPATCH` 与 `pyproject.toml` / `csrc/torch_bindings.cpp`，找不到定义先想生成代码和进程边界。**选题**：PyTorch 到 `actionable` 才发 PR；先查已修好，再查有没有人在做；vLLM 的 500 行 RFC 线和 6 个 open PR。**提交**：PyTorch 1500 行上限、关联 issue 或写明支持的 maintainer；vLLM 每次 push 后重发 `/ci run`、每个 commit 签名；同一条 merge rule 要匹配全部文件。**时间**：#185344 主要在数据，#47272 约 40 天等 review、9 天等 rebase；合入不等于进了最新版。**换项目**：七个问题；先机器检查，再近期做法，再较新的文字，最后问人。详见[第一章](#一总览系列回答的问题与主线)、[第三章](#三贯穿全系列的几条线)。
[^q2]: 用第五章的自测：A 组 10 题判断与计算，至少 8 题；B 组 6 题跨篇综合，至少 5 题；C 组 8 道面试题，每题说出一半以上要点。D 组的表给出「读过、掌握、能教人」三级的表现。详见[第五章](#五通关自测)。
