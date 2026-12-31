---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（05）：读懂一个新项目的贡献规则——以 SGLang 为例"
subtitle: "Reading the Contribution Rules of a New Project: SGLang as a Worked Example"
tags: [Open Source, SGLang, PyTorch, vLLM, CI, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-18
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、SGLang v1.0.1、PyTorch v2.16.0 发布于本文日期之后。

2026 年 10 月，一位开发者第一次给 SGLang 提 PR（[#43419](https://github.com/sgl-project/sglang/pull/43419)）。他把加载 MoE 量化权重时的内存峰值从 1.564 GiB 降到 0.391 GiB，描述按模板写全，还照着贡献指南补了一个回归测试，写明它在 `main` 上失败、改完之后通过。

接下来 76 天，没有 maintainer 留言。12 月 25 日，一位 maintainer 接手：先把 `main` 合进来，再提交一个 commit，标题是 "Remove added unit test"，然后发一条评论 `/tag-and-rerun-ci`。之后他又合了两次 `main`，每次都要重新发 `/approve-ci`。第二天，PR 合入了。

按 PyTorch 或 vLLM 的习惯看，这里有三件怪事：补好的测试被删了；测试在 76 天里一次都没跑；每推一个新 commit，都要有人重新批准。这三件事在 SGLang 的仓库里都查得到依据，只是分散在不同的文件里，有的文件之间说法还不一样。

[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)讲了 PyTorch 和 vLLM 的规则。换一个项目，那些答案大多不能直接用，能带走的是问题和查法。本文拿 SGLang 从头查一遍。

> **版本**：SGLang v1.0.1（2026-12-22 发布）、PyTorch v2.16.0、vLLM v0.35.0。第六章还会用到 SGLang `main` 分支上的 `AGENTS.md`：它在 v1.0.1 之后才加入，没有进任何正式版本，本文引用的是 commit `f9e4812cc32f509cd3fe09362424fb29a6eec8eb`（2026-12-28）里的内容。GitHub 上的 PR 和分支规则都查询于 2026-12-30。

本篇的核心问题：

> **给一个从没贡献过的项目提 PR，动手之前要查清哪几件事？[^q0] 文件里的说法和实际做法不一样时，听谁的？[^q1]**

## 一、总览

本文按查规则的顺序组织：先把要问的问题列出来，再去仓库里找答案，然后拿最近合入的 PR 核对，最后记成一页卡片。顺序不能反过来：从头通读文档，读完还是不知道自己漏了什么。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
%% 图：本篇主线：带着七个问题去 SGLang 的仓库里查，用最近合入的 PR 核对，记成一页规则卡
flowchart TB
    Z["<b>想给一个没贡献过的项目提 PR</b><br/>照搬 PyTorch 或 vLLM 的习惯会出错"]
    Q["<b>先列七个问题（第二章）</b><br/>• 动手前：要不要先讨论、测试要什么、本地跑什么<br/>• 开 PR：描述怎么写、AI 怎么用<br/>• 开 PR 后：谁能触发 CI、谁批准谁合入"]
    subgraph FIND["在 SGLang 上逐条查：先找文件，再查答案（第三到五章）"]
        direction TB
        A["<b>规则写在哪些文件里（第三章）</b><br/>• GitHub 指过去的 CONTRIBUTING.md 是没改过的模板<br/>• 写给人看的文件，和机器执行的文件<br/>• 两个问题在通用指南里没有答案"]
        B["<b>测试与描述（第四章）</b><br/>• 先问「以后什么改动会让它变红」<br/>• 改了输出附精度，改了速度附 benchmark<br/>• 标题格式由 CI 检查"]
        C0["<b>CI、批准与合入（第五章）</b><br/>• 没有 run-ci 标签，测试全部跳过<br/>• 每推一次，都要 maintainer 重新批准<br/>• 分支规则可以用 API 直接查"]
        A -->|"知道去哪查了，先查动手前的"| B
        B -->|"PR 开出来之后"| C0
    end
    D["<b>文字和实际不一致时听谁的（第六章）</b><br/>• 45 个首次贡献的 PR，10 个被 maintainer 删减了测试<br/>• 必过项没过，也有 17 个合入了<br/>• 判断顺序：机器、近期做法、较新的文字"]
    E["<b>一页规则卡（第七章）</b><br/>• 七个问题各一行，记出处和查询日期<br/>• 三个项目并排，差别最大的是谁放行 CI"]
    Z --> Q
    Q -->|"带着问题去找，不通读文档"| A
    C0 -->|"文档查完，再核对实际"| D
    D -->|"记下来，下次直接用"| E
    classDef start fill:#fdecea,stroke:#c62828;
    classDef ask fill:#fff3e0,stroke:#b45309;
    classDef find fill:#e3f2fd,stroke:#1565c0;
    classDef check fill:#f3e5f5,stroke:#7b1fa2;
    classDef card fill:#e8f5e9,stroke:#2e7d32;
    class Z start;
    class Q ask;
    class A,B,C0 find;
    class D check;
    class E card;
```

**说明**：

- **先列七个问题**：每个问题附上 PyTorch 和 vLLM 的答案，说明为什么要问（[第二章](#二先列七个问题)）。
- **规则写在哪些文件里**：用一条命令列出全部规则文件，分清哪些是写给人看的、哪些是机器执行的（[第三章](#三规则写在哪些文件里)）。
- **测试与描述**：什么测试能加、本地跑什么、标题和描述怎么写（[第四章](#四测试与描述)）。
- **CI、批准与合入**：推送之后停在哪里、该找谁（[第五章](#五ci批准与合入)）。
- **文字和实际不一致时听谁的**：查 45 个首次贡献者的 PR，看规则实际怎样执行（[第六章](#六文字和实际不一致时听谁的)）。
- **一页规则卡**：把答案、出处和日期记下来（[第七章](#七一页规则卡)）。

| 章 | 主题 | 内容 |
|---|---|---|
| 二 | 先列七个问题 | 问题清单<br/>PyTorch 与 vLLM 的答案 |
| 三 | 规则写在哪些文件里 | 列出规则文件的命令<br/>七个问题各查哪个文件<br/>没有写下来的两个问题 |
| 四 | 测试与描述 | 测试准入<br/>本地检查<br/>描述与标题 |
| 五 | CI、批准与合入 | `run-ci` 与逐个 commit 批准<br/>四种角色<br/>分支规则 |
| 六 | 文字和实际不一致时听谁的 | 45 个 PR 的统计<br/>两处不一致<br/>判断顺序 |
| 七 | 一页规则卡 | 三个项目并排<br/>空白模板 |
| 八 | 本文小结 | 要点、文件位置 |
| 九 | 自测 | 5 道题 |

Table: 本文的章节安排

## 二、先列七个问题

一个 PR 从动手到合入，每一步都可能被一条没读到的规则挡住。按先后顺序，要问的是这七个：

| 问题 | 没查清会怎样 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|---|
| 1、大改动要不要先讨论 | 写完才知道方向不被接受 | 要。PR 必须关联 `actionable` 的 issue，或写明支持它的 maintainer，否则自动关闭 | 架构改动超过 500 行要先有 RFC |
| 2、测试要什么 | 少了被打回，多了被删 | 新增或更新测试；检查数值的测试要能在各种设备上跑 | 有单元测试和集成测试；修 bug 要贴出修复前失败的输出 |
| 3、本地跑什么 | 推上去才发现格式不对 | `spin fixlint` | `pre-commit run` |
| 4、PR 怎么写 | 标题不合格式，检查直接变红 | Summary 只许人写，一段以内 | Motivation / Modifications / Result；标题以方括号标签开头 |
| 5、谁能触发 CI | 一直等一个不会自己开始的 CI | 推送后自动开始；第一次贡献可能要等 maintainer 允许运行 | 推送不触发；reviewer 发 `/ci run`，有 `ready` 或批准后作者也能发 |
| 6、谁批准、谁合入 | 批准的人不对，合不进去 | `merge_rules.yaml` 里对应规则的批准人；作者自己发 `@pytorchbot merge` | 至少一个批准；committer 合入 |
| 7、AI 怎么用 | PR 被关，甚至账号被封 | 可以用；AI 写的文字要标明，不收全自动生成的 PR | 可以用；要在描述里说明，提交里加署名 |

Table: 提 PR 之前要回答的七个问题，以及两个项目的答案

**说明**：

1. **第 1 到 4 个问题在动手前查**，答案会改变你写什么。第 7 个也要早查，它决定描述里哪些话能让工具代写。
2. **第 5、6 个问题决定推送之后等谁**。不知道答案，就分不清 PR 是在排队，还是根本没有开始。
3. **动手前还要查重**：有没有人在做，是不是已经修好了。查法各个项目都一样，见[《找到切入点》](/finding-your-entry-point-in-open-source.html)。

两个项目的规则为什么这样定，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。这里只要看出一点：同一个问题，两个项目的答案差别很大，所以不能猜。

## 三、规则写在哪些文件里

### 1. 先列出全部规则文件

GitHub 会替你找贡献指南：开 PR 的页面上有一个 "Contributing" 链接。用接口也能查到它指向哪里：

```bash title="GitHub 认为的贡献指南是哪个文件"
gh api repos/sgl-project/sglang/community/profile \
  --jq '.files.contributing.html_url'
```

```text title="返回的地址"
https://github.com/sgl-project/sglang/blob/main/docs/CONTRIBUTING.md
```

打开它，第一行写着："Customize this file: Tailor this template to your project"。这是文档工具自带的模板，没有改过，讲的是怎样编辑文档页面。**顺着 GitHub 的链接走，会读到一份和贡献代码无关的文件。**

所以不要只看一个入口，在仓库里按文件名把候选全列出来：

```bash title="列出和贡献规则有关的文件"
# 在 sglang/ 根目录执行，版本 v1.0.1
git ls-files | grep -iE \
  '(^|/)(contributing|maintainer|codeowners|agents|claude|governance)[^/]*$|pull_request_template|contribution_guide'
```

```text title="SGLang v1.0.1 的输出"
.github/CODEOWNERS
.github/MAINTAINER.md
.github/pull_request_template.md
docs/AGENTS.md
docs/CONTRIBUTING.md
docs/docs/developer_guide/contribution_guide.mdx
docs/docs/developer_guide/quantization_contribution_guide.mdx
docs/docs/hardware-platforms/ascend-npus/development/contribution_guide.mdx
docs/docs/sglang-diffusion/contributing.mdx
python/sglang/multimodal_gen/.claude/CLAUDE.md
```

真正的贡献指南是 `docs/docs/developer_guide/contribution_guide.mdx`，PR 模板和根目录的 `README.md` 链接的也是它。另外三份是量化、昇腾 NPU、扩散模型三个方向自己的补充，改到那里才需要读。

还有两处按文件名搜不到，要专门去看：

- **`.claude/rules/`**：写给编程助手的规则，一共 11 份。它们写得比给人看的指南更具体，因为助手要照着执行。人也应该读。
- **`.github/workflows/`**：CI 的配置。这里的条件判断是真正被执行的规则。

### 2. 七个问题各查哪个文件

把七个问题和文件对上，分成两类：写给人看的文件说明意图，机器执行的文件决定结果。

![SGLang v1.0.1 里七个问题各查哪个文件](/img/in-post/reading-contribution-rules-of-a-new-project-question-to-file.svg)

**说明**：

1. **先读中间一列，再用右边一列核对**。中间一列好读，但可能过时；右边一列难读，但它写什么，机器就做什么。
2. **有的规则只写在右边**。`workflows/close-stale-prs.yml` 每天运行一次，关闭没有写权限的作者的三类 PR：草稿或标了 WIP、21 天没更新的；同一个人开着超过 5 个、而且最近 7 天都没动过的；90 天没更新的。已经有人批准的 PR 不会被关。贡献指南没有介绍这几条。
3. **虚线框是空白**：第 1 和第 7 个问题在通用指南里没有答案，也没有自动检查。

想知道某条规则由哪个文件执行，拿规则里的专有名词去搜。例如贡献指南反复提到 `run-ci` 标签：

```bash title="从一个标签名找到执行它的配置"
# 在 sglang/ 根目录执行
grep -rlE 'run-ci|approve-ci' .github
```

结果里大多是各个硬件平台的测试配置，它们都调用同一个文件 `workflows/pr-gate.yml`，判断就写在那里（第五章）。

### 3. 没有写下来的两个问题

查不到答案也要记下来，再换一种办法找。

**1、大改动要不要先讨论。** 通用指南没有提 RFC，也没有写多少行以上要先开 issue。能找到的线索有两条：

- 量化方向的指南要求描述里写明 "The issue, design proposal, or roadmap item the PR follows"，说明这个方向默认先有讨论；
- `MAINTAINER.md` 按模块列出了负责人，例如调度器是 `@merrymercy`、`@hnyls2002`、`@cctry`。

没有写，不等于不需要。稳妥的做法是先开一个 issue 写清方案，提到对应模块的负责人，等到回应再写代码。

**2、AI 怎么用。** 通用指南和 PR 模板都没有提。只有扩散模型方向的 `contributing.mdx` 有一节，原文是："Vibe-coded PRs are welcome — we judge code quality, not how it was produced"，后面跟着三条要求：不要写多余的注释，不要捕获几乎不会发生的异常，提交前自己测过。

它没有要求声明用了 AI。实际做法可以从 PR 里看：第六章查的 45 个 PR 中，至少 9 个在描述里写明了用过 AI，都合入了。拿不准时，写明用了什么、自己验证了什么，在三个项目里都不会错。

## 四、测试与描述

### 1. 测试：先问以后什么改动会让它变红

这个问题有两份文件，说法不一样。

贡献指南的 "Run and add unit tests" 一节鼓励补测试：改了 `python/sglang/srt/` 下的文件，就去 `test/registered/unit/` 找对应的测试，"add coverage for your changes"。

`.claude/rules/unit-test-admission.md` 则规定了准入条件。每个测试都要能回答一个问题：

> what future diff would turn this case red?

也就是**以后什么样的改动会让它失败**。如果答案只有「改这个测试本身」，就应该删掉。能加的测试只有三类：

| 类别 | 保护什么 | 例子 |
|---|---|---|
| 真实 bug 的回归测试 | 发生过的问题不再出现；提交前要确认它在修复前失败、修复后通过 | 并发 bug 按出错的顺序重现一遍 |
| 推导出来的性质 | 要经过推理才能得到的结论 | 边界和对齐的计算、先进先出是否公平 |
| 容易漏改的对应关系 | 加了 X，忘了同步更新 Y | 注册表是否完整、字段序列化是否兼容 |

Table: SGLang v1.0.1 的单元测试准入条件

不能加的也有三类：断言代码显然会做的事，把实现照抄成断言，用随机压力测试去碰一个它碰不到的 bug。

拿引言的 #43419 对一下。它的测试检查三点：权重逐位相同、复用原来的存储、峰值低于一份权重的大小。作者写明了修复前会失败，看起来符合第一类，maintainer 还是删了，没有说明理由。可见准入条件是下限，满足了也不保证会留下。第六章会看到，这不是个例。

另外两个项目的侧重不同：vLLM 的 `tests/AGENTS.md` 要求修复用户能看到的 bug 时，至少有一个从入口测起的回归测试；PyTorch 要求检查数值的测试用 `instantiate_device_type_tests`，写一次就能在各种设备上跑。

### 2. 本地跑什么：照 lint 的配置跑

贡献指南给出的命令是：

```bash title="SGLang 推送前的本地检查"
pip3 install pre-commit
pre-commit install
pre-commit run --all-files
```

`workflows/lint.yml` 里跑的也是 pre-commit，所以本地通过，远端基本也会通过。它不看 `run-ci` 标签，没有放行的 PR 也会跑。

查这个问题时，顺手看一眼 `.pre-commit-config.yaml` 里 `repo: local` 那一段。那里是项目自己写的检查，也就是这个项目吃过亏的地方。SGLang 有一项叫 `check-registered-tests`，对应指南里的一条要求：新的测试文件要调用 `register_*_ci(...)` 登记，CI 靠登记信息找到它。

### 3. 描述和标题：标题由 CI 检查

PR 模板有五栏：Motivation、Modifications、Accuracy Tests、Speed Tests and Profiling、Checklist。中间两栏按改动填：

- **改了模型输出**（kernel 或前向计算）：附精度结果。指南给的是用 `sgl-eval` 跑 200 道 GSM8K，并提醒结果会有 1% 到 5% 的波动，只能用来发现明显的错误。
- **改了速度**：附 benchmark 和 profiling 的结果。

标题的格式是 `[Type] scope: title`，由 `workflows/pr-title.yml` 用正则表达式检查，而且是合入的必过项。Type 只有九种：`Feat`、`Fix`、`Refactor`、`Perf`、`Doc`、`Test`、`CI`、`Chore`、`Misc`。拿三个标题试一下：

| 标题 | 结果 | 原因 |
|---|---|---|
| `[Bugfix][Scheduler] Fix priority handling` | 不通过 | 这是 vLLM 的写法：`Bugfix` 不在九种里，也没有 `scope:` |
| `[Fix] Fix priority handling` | 不通过 | 少了 `scope:` |
| `[Fix] scheduler: Fix priority handling` | 通过 | |

Table: 用 pr-title.yml 的正则检查三个标题

改标题不用重新推送，改完检查会自己重跑。

## 五、CI、批准与合入

### 1. 推送之后停在哪一步

![没有写权限的作者推送一次之后，三个项目各在哪一步等人](/img/in-post/reading-contribution-rules-of-a-new-project-after-a-push.svg)

**说明**：

1. **PyTorch**：测试自动开始。第一次贡献时，workflow 可能要等 maintainer 允许才运行。
2. **vLLM**：推送不触发测试。在拿到 `ready` 标签或可信 reviewer 的批准之前，只能等 reviewer 发 `/ci run`；拿到之后，作者自己就能发。
3. **SGLang**：每个 commit 都要单独批准。批准过的 PR，再推一个 commit，测试又会跳过。

三个项目给出同样的现象：PR 开了，测试没有结果。该做的事却不一样，所以第 5 个问题一定要查清楚。

### 2. SGLang 的放行条件写在 pr-gate.yml

贡献指南用很长一节讲怎样触发 CI。先看执行判断的代码更快。`.github/workflows/pr-gate.yml` 里关键的一行是：

```javascript title="pr-gate.yml 判断一个 commit 能不能跑 CI"
const ok = labeled && (await headApproved() || await authorMayApprove());
```

三个条件的意思是：

- **`labeled`**：PR 带有 `run-ci` 标签；
- **`headApproved()`**：最新的 commit 上有一条由机器人写入的批准记录 `ci/run-ci-approved`；
- **`authorMayApprove()`**：作者本人有写权限，或者在 `.github/CI_PERMISSIONS.json` 里被允许放行。v1.0.1 的名单上有 92 人。

新人不满足第三条，所以标签和批准记录缺一不可。批准记录跟着 commit 走，新 commit 上没有，这就是每次推送都要重新批准的原因。对应的命令有三个：

| 命令 | 做什么 | 谁能用 |
|---|---|---|
| `/tag-and-rerun-ci` | 加 `run-ci` 标签，批准当前 commit，并重跑 | 有写权限的人，或名单里能放行的人 |
| `/approve-ci` | 只批准当前 commit，用在已经有标签的 PR 上 | 同上 |
| `/rerun-failed-ci` | 重跑失败、跳过、取消或超时的任务，**不会批准新 commit** | PR 作者可以用在自己的 PR 上 |

Table: SGLang 里和放行有关的三个评论命令

作者自己能做的，只有最后一个。前两个要请 maintainer 发。

查这一节时有四个容易踩的地方：

1. **只加标签没有用**。在网页上手动加 `run-ci`，不会留下批准记录。
2. **批准之后不要马上再推**。命令只批准评论发出之前就推送的 commit，再推一个就要重新批准。发得太早也不行：#43419 里，maintainer 推送之后一分钟发 `/approve-ci`，机器人回复没有批准任何 commit，原因是评论之后又推了 commit，或者新 commit 的 CI 还没有启动；过了两分多钟再发一次才行。所以改动攒齐了再推，推完再请人批准。
3. **草稿不会跑**。`pr-gate.yml` 对草稿一律跳过。
4. **有的规则写在 issue 里**。`MAINTAINER.md` 提到 [issue #21065](https://github.com/sgl-project/sglang/issues/21065)：它打开时，普通 PR 的 CI 全部暂停；正文里只要有一行 `MIN_BASE_SHA: <commit>`，分支里不包含这个 commit 的 PR 就不能跑，issue 关着也一样。2026-12-30 查询时，这个 issue 是关闭的，但那一行还在。PR 被提示 "rebase required" 时，来这里看。

### 3. 谁批准、谁合入

`MAINTAINER.md` 定义了四种角色：

| 角色 | 能做什么 | 你什么时候找他 |
|---|---|---|
| Merge Oncall | 推动 PR 合入；必要时可以绕过分支保护 | PR 没人看、CI 没人放行 |
| Codeowner | 批准自己负责的文件；每个受保护的文件至少要有一位 Codeowner 批准 | 等批准 |
| Write | 合入已经满足条件的 PR，不能绕过 | 都绿了，请人合入 |
| CI Oncall | 维护某种硬件的测试机器 | 测试机器本身出了问题 |

Table: SGLang 的四种维护角色

GitHub 会按 `.github/CODEOWNERS` 自动请求 review。自己也可以先查：匹配到多行时，**以最后一行为准**。例如 `python/sglang/srt/managers/scheduler_pp_mixin.py` 同时匹配目录那一行和文件自己那一行，生效的是后者，要找 `@ShangmingCai` 或 `@XucSh`。

文档会过时，分支规则不会。GitHub 有一个公开接口，直接返回合入 `main` 的条件：

```bash title="查一个仓库合入 main 的真实条件"
gh api repos/sgl-project/sglang/rules/branches/main --jq '
  .[] | select(.type=="required_status_checks" or .type=="pull_request")
  | .parameters
  | (.required_status_checks // [])[].context,
    (select(.require_code_owner_review)
     | "需要 CODEOWNERS 批准，至少 \(.required_approving_review_count) 个")'
```

```text title="SGLang 的返回（2026-12-30 查询）"
Check PR title
需要 CODEOWNERS 批准，至少 1 个
lint
pr-test-finish
```

也就是说，标题、lint、`pr-test-finish` 三项必过，还要 Codeowner 批准。`pr-test-finish` 是测试的汇总，测试因为没放行而跳过时，它会失败。

同一条命令换成 `vllm-project/vllm`，返回的必过项是 `DCO`、`buildkite/ci/pr`、`run / pre-commit` 和 `run / pre-run-check`，没有要求 CODEOWNERS 批准。换成 `pytorch/pytorch`，一项也没有返回，因为它的合入由机器人控制，条件写在仓库的 `.github/merge_rules.yaml` 里。**接口查不到，说明规则在别处，不是没有规则。**

## 六、文字和实际不一致时听谁的

### 1. 查最近合入的首次贡献

文档说的是应该怎样，合入的 PR 说明实际怎样。要看的不是熟人的 PR，他们有权限，流程不一样；要看和自己处境相同的人：第一次贡献就合入的。

本文的取样方法是：

1. 用 GitHub 搜索列出合入 `main` 的 PR，时间从北京时间 2026-12-24 08:00 到 12-30 查询时，共 732 个；
2. 去掉机器人、项目成员和协作者，以及 `CI_PERMISSIONS.json` 名单里的人；
3. 只留在这个仓库里总共只合入过一个 PR 的作者，剩下 45 个。

自己查不用这么全，挑几个就够：

```bash title="找一个仓库最近合入的外部 PR，并查作者合入过几个"
gh search prs --repo sgl-project/sglang --merged --merged-at ">=2026-12-24" \
  --json number,title,author,authorAssociation --limit 50
# 对感兴趣的作者
gh search prs --repo sgl-project/sglang --merged --author <作者> --json number
```

45 个 PR 的结果：

| 看什么 | 结果 |
|---|---|
| 从开 PR 到合入 | 中位数 21 天；最短 4 个多小时，最长 229 天；14 个超过 30 天 |
| 第一次有 maintainer 发命令放行 CI | 32 个有，距开 PR 中位数 13 天；另外 13 个一直没有 |
| 放行命令发了几次 | 32 个里有 21 个不止一次 |
| 从第一次放行到合入 | 中位数 1.4 天 |
| 谁合入 | 45 个里有 38 个由批准它的人合入；其中两位 maintainer 合入了 34 个 |
| 合入时带不带测试 | 29 个改了测试文件，其中 8 个新建了测试文件；16 个没有测试 |

Table: 2026-12-24 至 12-30 合入的 45 个首次贡献 PR

**说明**：

1. **时间几乎都花在等第一个人**。有人接手之后，一两天就合入了。所以 PR 开出来以后，要做的是找到对的 Merge Oncall，而不是反复检查 CI 为什么没跑。
2. **这些数字只说明合入的 PR**。没人理会的、被关掉的不在里面，不能拿 21 天当作预期。

### 2. 不一致之一：指南让补测试，合入前却被删了

45 个 PR 里，有 10 个的提交记录显示，maintainer 在合入前亲手删减了作者加的测试。其中 [#62327](https://github.com/sgl-project/sglang/pull/62327) 只改两行，maintainer 的 review 写的是："Removed the extra unit test"。

按 v1.0.1 的贡献指南，这些作者没有做错。变化发生在 v1.0.1 之后：

| 北京时间 | 发生了什么 |
|---|---|
| 12-22 | v1.0.1 发布，贡献指南写的是补测试 |
| 12-25 12:58 至 13:26 | maintainer 接连在 4 个 PR 里删掉作者加的测试，包括 #43419 |
| 12-25 15:42 | [#61446](https://github.com/sgl-project/sglang/pull/61446) 合入：新增 `AGENTS.md`，贡献指南和 PR 模板也一起改了 |
| 12-28 | #62327 的测试在合入前被删 |

Table: SGLang 的测试规则在一周内的变化

`AGENTS.md` 里的新规则是："Default to **no new committed unit test**"，默认不提交新的单元测试，用已有的测试、端到端测试或者仓库外的临时脚本来验证。准入条件也从三类改成四类：真实 bug 的回归、不那么显然的不变量、安全边界、全仓库的结构规则。

**说明**：

- **做法先变，文字后改**，只隔了几个小时。文字没改的那段时间，只有最近的 PR 能告诉你规则变了。
- **读发布版本里的指南，读到的是旧规则**。PR 是合入 `main` 的，规则也要读 `main` 上的。本文引用 v1.0.1 是为了让读者能核对，自己提 PR 时，应当看当天的 `main`。

怎样发现文字刚变过？查规则文件的提交历史：

```bash title="查规则文件最近什么时候改过"
for f in AGENTS.md docs/docs/developer_guide/contribution_guide.mdx .github/pull_request_template.md; do
  gh api "repos/sgl-project/sglang/commits?path=$f&per_page=3" \
    --jq '.[] | .commit.committer.date + " " + (.commit.message | split("\n")[0])'
done
```

新规则也不是一律不加：45 个 PR 里，29 个合入时仍然带着测试，大多是加在已有的文件里。所以现在的做法是，修了真实的 bug，就在已有的测试文件里加一个用例，并写明它在修复前会失败；其余的改动，把验证过程写进描述。

### 3. 不一致之二：必过项没过，也合入了

贡献指南写着：没有 `run-ci`，`pr-test-finish` 会失败，"so the PR cannot merge"。可是 45 个 PR 里，有 17 个合入时 `pr-test-finish` 是失败的，其中 13 个从来没有加过 `run-ci`。

以 [#62386](https://github.com/sgl-project/sglang/pull/62386) 为例，它修复一处数值问题。时间线是（北京时间）：

1. 12-28 15:05，作者开 PR；
2. 12-30 20:33，maintainer 批准，并发 `/rerun-test`，只跑和改动有关的那一个测试文件；
3. 测试通过；
4. 21:31，同一位 maintainer 合入。全套测试一次都没有跑过。

这在规则里有依据：`MAINTAINER.md` 允许 Merge Oncall 在 CI 不稳定或响应太慢时绕过分支保护。13 个没有 `run-ci` 的 PR 里，10 个是先用 `/rerun-test` 跑了相关的测试，再合入的。

作者能从中学到的，不是可以不跑 CI，这个权力在 maintainer 手里。能做的是**在描述里写清楚哪个测试文件覆盖了这次改动**，这样 maintainer 用一条 `/rerun-test` 就能验证，不必等全套测试。

### 4. 判断顺序

遇到不一致，按这个顺序判断：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：规则说法不一致时的判断顺序
flowchart TB
    S["两处说法不一样"] --> Q1{"有机器在检查吗？<br/>workflow、分支规则"}
    Q1 -->|"有"| M["<b>先满足机器的条件</b><br/>• 标题格式、lint、标签<br/>• 例外只有 maintainer 能开"]
    Q1 -->|"没有"| Q2{"最近几周合入的外部 PR，<br/>做法一致吗？"}
    Q2 -->|"一致"| P["<b>照最近的做法</b><br/>• 看和自己处境相同的作者<br/>• 看 maintainer 合入前改了什么"]
    Q2 -->|"不一致，或找不到"| Q3{"规则文件最近改过吗？"}
    Q3 -->|"改过"| N["<b>以 main 上较新的为准</b><br/>• 查提交历史，读改规则的那个 PR"]
    Q3 -->|"没有"| A["<b>在 PR 里问一句</b><br/>• 写明两处出处和自己的打算<br/>• 只提到负责这个模块的人"]
```

两个例子正好走了不同的分支。加不加测试没有机器检查，最近的做法也很明显，所以照最近的做法。必过项有机器检查，所以先满足它；那 17 个是 maintainer 开的例外，不能自己指望。

## 七、一页规则卡

查完的答案记成一页，每一行都带出处和日期。三个项目并排是这样：

| 问题 | PyTorch v2.16.0 | vLLM v0.35.0 | SGLang v1.0.1 |
|---|---|---|---|
| 1、先讨论 | 关联 `actionable` issue，或写明支持的 maintainer<br/>`CONTRIBUTING.md` | 架构改动超过 500 行要 RFC<br/>`docs/contributing/README.md` | 没有写；先开 issue 问模块负责人<br/>`MAINTAINER.md` |
| 2、测试 | 新增或更新；数值测试跨设备<br/>`AGENTS.md` | 贴出修复前失败的输出<br/>`tests/AGENTS.md` | 三类可加；`main` 上已改为默认不加<br/>`unit-test-admission.md` |
| 3、本地跑 | `spin fixlint` | `pre-commit run` | `pre-commit run --all-files` |
| 4、描述 | Summary 只许人写<br/>PR 模板 | 三栏，`[Bugfix][Scheduler] …`<br/>PR 模板 | 五栏，`[Fix] scheduler: …`<br/>`pr-title.yml` |
| 5、触发 CI | 推送自动跑 | `/ci run`；有 `ready` 或批准后作者能发<br/>`run_ci_command.py` | 每个 commit 要 `/approve-ci`<br/>`pr-gate.yml` |
| 6、批准与合入 | 规则里的批准人；作者发 `@pytorchbot merge`<br/>`merge_rules.yaml` | 一个批准，committer 合入 | Codeowner 批准，有写权限的人合入<br/>`CODEOWNERS`、分支规则 |
| 7、AI | 要标明，AI 内容放 Agent details<br/>`AI_POLICY.md` | 要说明，提交加署名<br/>`docs/contributing/README.md` | 通用指南没有写；扩散方向欢迎，看质量<br/>`sglang-diffusion/contributing.mdx` |

Table: 三个项目的贡献规则卡（查询于 2026-12-30）

差别最大的是第 5 行：PyTorch 由机器放行，vLLM 由人放行一次，SGLang 由人逐个 commit 放行。这也决定了推送的习惯：在 PyTorch 上可以多推几次看结果，在 SGLang 上应当在本地改好再推。

给自己的下一个项目填一份，放进贡献日志 `contrib-log.md`：

```markdown title="规则卡模板"
规则卡：<项目>，读的是 main 的 <commit>，查询于 <日期>

| 问题 | 答案 | 出处（文件或命令） | 机器检查吗 |
|---|---|---|---|
| 1 先讨论 |  |  |  |
| 2 测试 |  |  |  |
| 3 本地跑 |  |  |  |
| 4 描述 |  |  |  |
| 5 触发 CI |  |  |  |
| 6 批准与合入 |  |  |  |
| 7 AI |  |  |  |

核对过的外部 PR：#___、#___、#___
- 等了多久、谁放行 CI、谁合入：
- maintainer 合入前改了什么：
- 和文档不一致的地方：
```

「机器检查吗」这一列不要省：填「是」的，必须一次做对；填「否」的，下次提 PR 之前要再看一眼最近的做法。

## 八、本文小结

### 1. 要点回顾

- **带着七个问题去查**：要不要先讨论、测试要什么、本地跑什么、PR 怎么写、谁能触发 CI、谁批准谁合入、AI 怎么用。前四个和最后一个在动手前查。
- **GitHub 指过去的贡献指南可能是错的**。SGLang 的 `docs/CONTRIBUTING.md` 是没改过的模板，真正的在 `docs/docs/developer_guide/`。用 `git ls-files` 按文件名列一遍，再看 `.claude/rules/` 和 `.github/workflows/`。
- **写给人看的文件说明意图，机器执行的文件决定结果**。合入 `main` 的条件可以用 `gh api repos/<仓库>/rules/branches/main` 直接查。
- **SGLang 逐个 commit 放行 CI**：要有 `run-ci` 标签，还要最新的 commit 被批准。推一次，批准就作废一次。
- **文字和实际不一致时**，先满足机器检查的条件，再看最近合入的外部 PR，然后看 `main` 上较新的文字，还不清楚就问。
- **没有写也是一种答案**，要记下来，并换一种办法确认。

### 2. 本篇涉及的文件位置

| 路径 | 内容 |
|---|---|
| sglang `docs/docs/developer_guide/contribution_guide.mdx` | 贡献指南：本地检查、测试、标题、触发 CI |
| sglang `.github/MAINTAINER.md` | 四种角色、合入流程、模块负责人、CI 维护模式 |
| sglang `.github/pull_request_template.md`、`workflows/pr-title.yml` | 描述的五栏；标题检查 |
| sglang `.github/workflows/pr-gate.yml`、`CI_PERMISSIONS.json` | CI 放行条件；能放行的人 |
| sglang `.github/workflows/close-stale-prs.yml` | 自动关闭 PR 的三条规则 |
| sglang `.github/CODEOWNERS` | 每个目录由谁批准 |
| sglang `.claude/rules/unit-test-admission.md` | 单元测试准入条件 |
| sglang `docs/docs/sglang-diffusion/contributing.mdx` | 扩散方向的规则，含 AI 一节 |
| sglang `AGENTS.md`（`main`，commit `f9e4812`） | 默认不提交新的单元测试 |
| pytorch `CONTRIBUTING.md`、`AI_POLICY.md`、`.github/PULL_REQUEST_TEMPLATE.md`、`.github/merge_rules.yaml` | PR 流程与前置条件；AI 政策；描述模板；批准规则 |
| vllm `docs/contributing/README.md`、`tests/AGENTS.md`、`.github/PULL_REQUEST_TEMPLATE.md` | RFC 门槛、标题、`/ci run`、AI 要求；测试要求；描述模板 |
| vllm `.github/workflows/scripts/run_ci_command.py` | 谁能发 `/ci run` 的判断 |

Table: 本篇涉及的文件位置

## 九、自测

1. 你给 SGLang 提的 PR 已经跑过一次 CI。按 review 意见推了一个新 commit，等了一天，测试没有动静。原因是什么，该怎么办？

   <details markdown="1"><summary>答案</summary>

   批准记录跟着 commit 走，新 commit 上没有，测试被跳过了。请一位 maintainer 发 `/approve-ci`。自己发 `/rerun-failed-ci` 没有用，它不会批准 commit。

   </details>

2. 把 vLLM 的标题 `[Bugfix][KV Offload] Fix block accounting` 原样用在 SGLang，会怎样？改成什么？

   <details markdown="1"><summary>答案</summary>

   "Check PR title" 失败，它是必过项。`Bugfix` 不在九种 Type 里，而且缺少 `scope:`。可以改成 `[Fix] mem_cache: Fix block accounting`。

   </details>

3. 一个新项目根目录没有 `CONTRIBUTING.md`。怎样最快找到它的规则？

   <details markdown="1"><summary>答案</summary>

   用 `git ls-files` 按文件名搜 contributing、maintainer、codeowners、agents 和 PR 模板；顺着 PR 模板里的链接找到正式的指南；再看 `.github/workflows/`，并用 `gh api repos/<仓库>/rules/branches/main` 查必过项。GitHub 自动给出的链接要打开确认，它可能指向没改过的模板。

   </details>

4. 用分支规则接口查 `pytorch/pytorch`，没有返回任何必过项。能不能说 PyTorch 合入没有条件？

   <details markdown="1"><summary>答案</summary>

   不能。PyTorch 由 `@pytorchbot merge` 合入，条件写在 `.github/merge_rules.yaml`：每条规则列出文件范围、批准人和必过的检查。

   </details>

5. 贡献指南说要补测试，但最近几个外部 PR 的测试都被 maintainer 删了。你修了一个真实的 bug，该不该加测试？

   <details markdown="1"><summary>答案</summary>

   先查规则文件在 `main` 上的最新版本。SGLang 现在默认不加，但真实 bug 的回归测试仍然可以加：放进已有的测试文件，写明它在修复前失败、修复后通过，并把验证过程写进描述。maintainer 仍然可能删掉它，那不影响合入。

   </details>

[^q0]: 七件事：大改动要不要先讨论、测试要什么、本地跑什么、PR 怎么写、谁能触发 CI、谁批准谁合入、AI 怎么用。前四件和 AI 的规则在动手前查，因为它们会改变你写什么；CI 和批准的规则决定推送之后该等谁。每件事都要找到出处：写给人看的文件，以及机器执行的 workflow 和分支规则。详见[第二章](#二先列七个问题)、[第三章](#三规则写在哪些文件里)。
[^q1]: 先满足机器检查的条件，例外只有 maintainer 能开；没有机器检查的，照最近合入的外部 PR 的做法；做法也不一致，就以 `main` 上较新的文字为准；还不清楚，就在 PR 里问负责这个模块的人。SGLang 的例子：指南让补测试，45 个首次贡献的 PR 里却有 10 个被 maintainer 删减了测试，几个小时后规则文字也改成了默认不加。详见[第六章](#六文字和实际不一致时听谁的)。
