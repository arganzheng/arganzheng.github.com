---
layout: post
title: AI-Infra 开源贡献指南（总纲）
subtitle: A Guide to Contributing to AI-Infra Open Source Projects
tags: [Open Source, PyTorch, vLLM, AI, AI-Infra]
catalog: true
date: 2026-10-13 22:00:00
updated: 2027-01-02
---

> **更新 @2026-12-31**：本系列引用的软件版本见[项目与版本基线](#项目与版本基线)。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。

## 内容简介

《AI-Infra 开源贡献指南》面向已经能读懂一部分源码、想把自己的第一个改动合入 PyTorch、vLLM 这类大型 AI-Infra 项目的工程师。它不讲任何一层的技术原理，只讲一件事：**如何进入并参与建设一个百万行的开源项目**。

它回答的问题是：

> **面对一个百万行的开源项目，如何找到切入点、做出一个能被合入的改动？[^q0]**

这个问题在技术上并不深，却拦住了很多有能力的人。一个能写出高质量 kernel 的工程师，可能在 PyTorch 的 `aten/` 目录前不知从何读起；一个能修 bug 的人，可能不知道 vLLM 的 CI 为什么没有跑、PR 为什么三周没人看。这些障碍与 CUDA 或 Python 无关，与**项目的运作方式**有关：

- 代码怎么组织：→ 目录地图、入口点、符号追踪、测试即文档、历史即注释
- 工作从哪里来：→ issue 标签、RFC、roadmap、CI 失败、性能回归、文档与类型缺口
- 改动怎么被接受：→ 最小 diff、测试、benchmark、PR 描述、CI 矩阵、review 往返
- 人怎么打交道：→ maintainer 的时间预算、review 文化、被拒后怎么办、AI 辅助的项目政策
- 换一个项目怎么办：→ 规则写在哪些文件里，文字和实际不一致时听谁的

系列以 PyTorch 和 vLLM 为主要样本，因为它们代表两种典型风格：PyTorch 历史长、治理成熟，把规则写进标签、机器人和合入配置；vLLM 约两周发一版，规则更多写在文档里，由 reviewer 按需放行。同一个环节，两个项目的做法往往不同：

| 环节 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|
| 贡献文档 | `CONTRIBUTING.md`，流程与技术都在里面 | `docs/contributing/README.md` 与 `AGENTS.md` |
| 动手的前提 | 关联 `actionable` 的 issue，或写明支持的 maintainer，否则 PR 自动关闭 | 小改动直接开 PR |
| 大改动的入口 | `pytorch/rfcs` 仓库 | `[RFC]` issue 模板；超过 500 行的架构改动先有 RFC |
| 本地检查 | `spin fixlint`（底层是 lintrunner） | `pre-commit run` |
| PR 描述 | Summary 只许人写，AI 的内容放 Agent details | Motivation / Modifications / Result；标题带 `[Kernel]` 等前缀 |
| 签名 | CLA，签一次 | DCO，每个 commit 带 `Signed-off-by` |
| CI | GitHub Actions，推送后自动跑，`ciflow/` 标签加跑 | Buildkite，由 `/ci run` 触发，按改动的文件选任务 |
| review 之前 | 自动 review 先过一遍，通过了才轮到人看 | reviewer 分派之后直接看 |
| 合入 | 作者发 `@pytorchbot merge`，`merge_rules.yaml` 定谁能批准 | 至少一个批准，由 committer 合入 |

Table: 同一环节 PyTorch 与 vLLM 的做法

第三个项目是 SGLang。[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)拿它从头查一遍规则，说明这些方法怎样用在一个没贡献过的项目上。

## 缩写

{% include glossary-table.html series="contributing-to-ai-infra-open-source" %}

## 为什么写这个系列？

### 技术能力和贡献能力是两回事

AI-Infra 的学习路径最终指向一个目标：能够阅读、修改和贡献核心项目。前两步在每一层的技术材料里都有覆盖，第三步却几乎没有人系统地讲。结果是很多工程师停在"能在本地改出来"和"能合进上游"之间：

- 花一周写了一个 kernel，提交后发现三个月前已经有人开了 PR；
- 改动是对的，但 PR 一次改了 40 个文件，reviewer 不知道从哪看起，搁置；
- 测试过了，但没有 benchmark 数据，reviewer 问"快了多少"，答不上来；
- CI 红了，不知道是自己的问题还是 main 本来就是红的；
- 提了 issue 描述一个新功能，附上一大段方案，被 maintainer 直接关闭。

> [!NOTE] Java 经验参照：内部 code review 与上游 review
>
> 这几种失败方式，在公司内部的 code review 里大半不会发生，而你已经做过的那部分迁过来基本能用：改动要有人批准才能进主干、CI 必须绿、commit 带上 issue 号、大改动先在设计评审上过一遍。差别全在 reviewer 这一侧。内部 review 是排期内的工作——你可以在群里催、可以让 TL 指派人看，review 时间是公司出的成本；上游 maintainer 没有义务看你的 PR，没有 SLA，也没有人替你排期，项目文档里写的只是期望值（PyTorch 是等 reviewer 超过一周可以留言提醒；vLLM 是 2–3 天更新一次状态、7 天没人看可以提醒），而[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)里那个 vLLM PR 等了 47 天才有 maintainer 看。所以「先提交上去再在评论里讨论」这种内部常见的节奏在这里行不通：本系列讲的规则，几乎每一条都是在替 maintainer 省时间。另一处对不上的是责任边界：内部 fork 里改完、上线、没出问题就算结束，上游合入意味着这行代码带着你的名字留在仓库里，几年后排查的人会 `git blame` 到它——这也是两个项目都把 AI 辅助贡献写成硬规则的原因。

这些失败与技术水平无关，是不知道项目的规则。规则大部分写在仓库里——`CONTRIBUTING.md`、PR 模板、CI 配置、merge 规则——但散落各处，没有人告诉你先看哪个。

### 大型代码库需要一套专门的阅读方法

PyTorch 的源码树有几百万行，`test/` 目录下有两百多个条目；vLLM 小一些，也远超一个人能通读的规模。面对这种体量，"从头读"和"随便点开一个文件读"都是错的。有效的读法是有目标的：从一个符号、一个报错、一个 issue 出发，用工具追到底，只读路径上的东西。这套方法需要练习，也需要知道每个项目自己提供了哪些辅助：PyTorch `CONTRIBUTING.md` 里的 "Codebase structure" 一节、`torchgen` 生成的代码在哪里、vLLM 的 `docs/contributing/` 目录、两个项目的测试如何按目录组织。

### 每个项目的规则都在变，但变化有规律

2026 年这些项目的贡献规则变了不止一轮：

- **PyTorch** 把流程从 wiki 搬进了 `CONTRIBUTING.md`：issue 有五种状态标签，PR 有明确的前置条件，不满足就自动关闭；PR 先过自动 review，才轮到人看。
- **vLLM** 的 PR 模板从 Purpose / Test Plan / Test Result 换成了 Motivation / Modifications / Result，CI 改由评论命令触发，并给没有写权限的人设了 6 个 open PR 的上限。
- **对 AI 辅助贡献的态度**写成了条文：PyTorch 有 `AI_POLICY.md`，vLLM 在贡献指南和 `AGENTS.md` 里规定了要声明什么、怎样署名。

细节会继续变，背后的逻辑稳定：maintainer 的 review 时间是项目最稀缺的资源，所有规则都是为了保护它。理解了这一点，规则变了也能自己推出新的做法。本系列讲规则，也讲规则背后的逻辑。

### 现有材料的断层

- **项目自己的贡献文档**是权威来源，但它们假设读者已经知道开源怎么运作，只讲本项目的特殊之处，而且分散在 `CONTRIBUTING.md`、wiki、issue 模板、CI 配置里；
- **通用的开源贡献指南**讲 fork、branch、PR 的基本操作，不涉及百万行项目的阅读方法，也不涉及 benchmark 数据、CI 硬件矩阵这些 AI-Infra 特有的要求；
- **"第一个 PyTorch PR"类博客**记录了一次经历，缺少可迁移的方法。

本系列讲的是中间这一段：从「会用 git 和 GitHub」，到「能在 PyTorch 或 vLLM 里独立完成一次从 issue 到合入的全流程」。


## 适合哪些读者？

| 你的情况 | 重点读什么 |
|---|---|
| 在本地改出过能跑的东西，准备提第一个 PR（本系列的主要读者） | 按顺序读完，边读边填贡献日志 |
| 提过 PR 但没有合入，或者合入过程很痛苦 | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html)：哪些问题可以避免，哪些是正常成本，被拒之后怎么办 |
| 团队维护着 PyTorch 或 vLLM 的内部 fork，每次升级都要重新打补丁，想把改动推回上游 | 全系列作入门材料，[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)的两个案例当范例 |
| 要贡献的是另一个项目 | [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)：带着七个问题去查 |

Table: 不同读者的重点

## 系列的整体主线

前三篇按一次贡献的自然顺序推进：先读懂、再找到、再做出。第四篇用两个已经合入的真实 PR 对账，看时间花在哪里；第五篇换一个项目再走一遍。它们首尾相接：[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)读的是上一个贡献者留下的测试与 commit message，[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)要求你把同样这两样写准，下一个人读的就是你留下的东西。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 600}}}%%
%% 图：全系列主线：读懂代码，找到要做的事，做出能合入的改动，用两个真实 PR 对账，再换一个项目
flowchart TB
  WHY["<b>所有规则保护的是同一样东西</b><br/>• maintainer 的 review 时间是项目最稀缺的资源<br/>• 规则细节一两年变一轮，这条逻辑不变"]
  READ["<b>先读懂：读上一个贡献者留下的东西</b><br/>《读懂一个百万行的代码库》<br/>• 从报错定位到一个函数<br/>• 把名字映射到实现的登记表<br/>• 测试当规格、git 历史当注释"]
  PICK["<b>再找到：读 maintainer 已经写出的需求</b><br/>《找到切入点》<br/>• 标签与状态机、RFC、roadmap<br/>• CI 失败、性能回归、成体系的缺口<br/>• 动手前查重：有没有人在做，是不是已经修好"]
  MAKE["<b>再做出：留下给下一个人读的东西</b><br/>《做出一个能被合入的改动》<br/>• 最小 diff、测试、数字、本地 lint<br/>• AI 政策、描述、签名<br/>• CI → review → 合入"]
  CASE["<b>对账：这一圈实际花掉多少时间</b><br/>《两个真实 PR 的完整走读》<br/>• PyTorch #185344：提过两百多个 PR 的老贡献者<br/>• vLLM #47272：第一次给 vLLM 提 PR 的外部作者<br/>• 哪些做法新人能照做，哪些要写权限"]
  MOVE["<b>换一个项目再走一遍</b><br/>《读懂一个新项目的贡献规则》<br/>• 同样的七个问题，拿 SGLang 逐条查出答案<br/>• 查到的规则记成一页规则卡"]
  WHY -->|"规则为什么这样定，先有数"| READ
  READ -->|"代码能读了，找一件值得做的事"| PICK
  PICK -->|"选定一个，动手"| MAKE
  MAKE -->|"规则讲完，看真实的 PR 怎样走"| CASE
  CASE -->|"方法能不能带走"| MOVE
  MAKE -. "你留下的测试与 commit message，就是下一个人要读的东西" .-> READ
  classDef why fill:#f5f5f5,stroke:#616161;
  classDef read fill:#e3f2fd,stroke:#1565c0;
  classDef make fill:#fff3e0,stroke:#b45309;
  classDef case fill:#f3e5f5,stroke:#7b1fa2;
  classDef move fill:#e8f5e9,stroke:#2e7d32;
  class WHY why;
  class READ,PICK read;
  class MAKE make;
  class CASE case;
  class MOVE move;
```

**说明**：

- **[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)**：目录地图、入口点、符号追踪、测试与历史。这一篇读的全是别人留下的东西：把名字映射到实现的登记表、当规格用的测试、当注释用的 `git log`。
- **[《找到切入点》](/finding-your-entry-point-in-open-source.html)**：issue、RFC、roadmap、CI 失败、性能回归、缺口。选题不是想一个点子，是去读 maintainer 已经写出来的需求。
- **[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)**：diff、测试、benchmark、描述、CI、review。每一步的产出分两类：一类给 reviewer 看（描述、CI 状态、标签），一类留给几年后的人看（代码、测试、commit message）。
- **[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)**：把前三篇的规则放到两条真实的时间线上，看哪一段是这个项目的正常成本，哪一段是自己耽误的。
- **[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)**：前四篇的具体规则换个项目就不适用，能带走的是问题和查法。

| 篇 | 方法 | 工具 | 项目 |
|---|---|---|---|
| [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) | <span style="white-space:nowrap">有目标的阅读</span> | ripgrep / clangd / git log | PyTorch 与 vLLM 逐环节对照 |
| [《找到切入点》](/finding-your-entry-point-in-open-source.html) | <span style="white-space:nowrap">有依据的选题</span> | gh CLI / 标签 / 项目看板 | ^^ |
| [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) | <span style="white-space:nowrap">可验证的改动</span> | spin / pre-commit / CI 配置 | ^^ |
| [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) | <span style="white-space:nowrap">完整流程的复盘</span> | PR 页面与 CI 日志 | ^^ |
| [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) | <span style="white-space:nowrap">带着问题查规则</span> | gh api / workflow 文件 | SGLang，与前两个项目并排 |

Table: 每一篇的方法、工具与用到的项目

## 章节结构与分章导读

### 1. 读懂一个百万行的代码库

[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)讲阅读方法。它不假设读者要读哪一层的代码，只讲面对任何一个大型项目都要做的几件事：

- **先画地图，再找入口**：PyTorch 从 `c10/` 到 `torch/` 分四层，一个 API 名沿 `native_functions.yaml` 追到 kernel；vLLM 从 `vllm serve` 经 API server、ZMQ 走到 EngineCore。
- **「找不到定义」多半是生成代码**：认出哪些文件构建时才有，回到登记表就能继续追，不用先构建。
- **测试是规格，历史是注释**：一个函数该有什么行为看测试，为什么写成这样看引入它的 PR，修复进了哪个版本看 tag。
- **两小时定位流程**：把上面几步排成一张时间表，用 `torch.logaddexp` 和一个 vLLM 的真实报错各走一遍。

核心问题是：

> **给你一个从未见过的百万行仓库和一个报错信息，两小时之内你能把它定位到一个文件的一个函数吗？[^q1] 靠什么？[^q2]**

实践：为自己选定的项目建立一份「项目地图」，写下目录职责、构建命令、测试入口、常用搜索。这是贡献日志的第一页。

### 2. 找到切入点：从 issue、RFC 到性能回归

[《找到切入点》](/finding-your-entry-point-in-open-source.html)讲选题。很多贡献失败不是因为做错了，而是选错了：没人要的、别人已经在做的、需要先讨论却直接动手的。

- **maintainer 写明想要什么**：PyTorch 看 issue 的状态标签，只有 `actionable` 表示有人愿意 review；vLLM 看 `help wanted` 和 Job Board；大改动先走 RFC。
- **没有写成任务、但同样需要人做的**：CI 失败、性能回归、成体系的文档与类型缺口、补测试、复现。
- **动手前查重**：先查是不是已经修好，再查有没有人在做，最后按一张表判断这个题一周后会不会被关。

核心问题是：

> **一个项目每天新增几十个 issue、几十个 PR。maintainer 最希望有人来做的是哪一类工作？[^q3] 你怎么判断自己选的题不会在一周后被关闭？[^q4]**

实践：从 PyTorch 或 vLLM 各挑三个候选，记录来源、查重结果、预计规模、要不要先讨论，最后选定一个。

### 3. 做出一个能被合入的改动

[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)讲从改动到合入的全过程。技术上正确只是必要条件，还要让 reviewer 用最少的时间确认它正确、有价值、不会带来维护负担。

- **本机：先证明它对**：一个 PR 只做一件事，测试在修复前失败、修复后通过，性能改动带数字，推之前先过 lint。
- **开 PR：说清楚改了什么、谁负责**：哪些栏只许人写、哪些要声明用了 AI，两个项目的描述模板与签名。
- **CI：什么会跑，红了怎么办**：改动的文件怎样决定跑哪些任务，没跑、main 也红、偶发、自己的四种情况各怎么处理。
- **review 与结局**：三种意见怎样回，批准了为什么仍合不进，修复怎样进发布版本，被拒之后怎么办。

核心问题是：

> **reviewer 打开你的 PR，只有十分钟。这十分钟里他要确认什么？[^q5] 你的 diff、描述、测试、CI 状态分别替他回答了哪个问题？[^q6]**

实践：为选定的切入点写出完整的 PR 草稿，在本地跑过 lint 和相关测试，并记录每一次 review 往返。

### 4. 两个真实 PR 的完整走读：PyTorch 与 vLLM

[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)选了两个已经合入的 PR：PyTorch #185344 改算子用哪个库来算，作者是长期贡献者；vLLM #47272 修一处启动检查，作者第一次给 vLLM 提 PR。

- **同样七个阶段**：起点、阅读、diff、测试与数据、CI、review、合入之后，每一步都给出查证的命令。
- **时间去了哪里**：把时间戳排成时间线，分清等待、往返、CI 和作者自己的工作。
- **新人能照做哪些**：逐环节对照，哪些做法靠写权限，哪些人人都能做。

核心问题是：

> **两个都是「小」PR，却各花了作者一到几周。这些时间花在哪里了？[^q7] 哪些是可以省的，哪些是这个项目的正常成本？[^q8]**

实践：按同样的格式复盘自己提交的那个 PR，无论它最终合入了还是没有。

### 5. 读懂一个新项目的贡献规则：以 SGLang 为例

[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)换一个项目，把规则从头查一遍。

- **带着七个问题去查**：要不要先讨论、测试要什么、本地跑什么、PR 怎么写、谁能触发 CI、谁批准谁合入、AI 怎么用。
- **规则写在两类文件里**：写给人看的文件说明意图，机器执行的 workflow 和分支规则决定结果。
- **拿最近合入的 PR 核对**：查 45 个首次贡献的 PR，看规则实际怎样执行，文字和做法不一致时按什么顺序判断。

核心问题是：

> **给一个从没贡献过的项目提 PR，动手之前要查清哪几件事？[^q9] 文件里的说法和实际做法不一样时，听谁的？[^q10]**

实践：为自己的下一个项目填一页规则卡，每一行都带出处和查询日期。

### 6. 系列总结与通关自测

[《系列总结与通关自测》](/contributing-to-ai-infra-open-source-series-recap-and-self-test.html)不讲新内容：把五篇正文压成一张「问题、结论、必记数字」的表并逐篇回顾，梳理贯穿全系列的几条线与常见误区，再给一套通关自测，有判断与计算、跨篇综合和面试题。各篇末尾的自测检验一篇读懂了没有，这一篇检验五篇能不能连起来用。

## 贯穿全系列的实践线

本系列的练手项目不是代码，是一份**贡献日志**：一个由读者自己维护的 Markdown 文件，从选项目开始，记录到第一个 PR 合入（或明确放弃）为止。它让每一步都留下可以回看的依据：

| 哪一篇 | 日志新增的这一页 | 页上要填的东西 |
|---|---|---|
| [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) | 项目地图 | 目录职责<br/>构建命令<br/>测试入口<br/>常用搜索<br/>追过的符号路径 |
| [《找到切入点》](/finding-your-entry-point-in-open-source.html) | 切入点清单 | 六个候选与各自的来源<br/>查重结果<br/>预计规模<br/>是否需要先讨论<br/>最终选定哪一个 |
| [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) | PR 草稿与往返记录 | diff 摘要<br/>测试清单<br/>benchmark 数据<br/>描述初稿<br/>本地 lint 与测试结果<br/>每轮 review 意见与回应 |
| [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) | 复盘 | 按走读格式重述自己的 PR<br/>时间花在哪<br/>下次可以省掉什么 |
| [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) | 规则卡 | 七个问题的答案与出处<br/>有没有机器检查<br/>核对过的外部 PR |

Table: 贡献日志的五页与每页要填的东西

做完[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)这一篇，读者应该有一个真实提交到 PyTorch 或 vLLM 的 PR；做完[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)，应该有一份能给团队里下一个人看的复盘。日志不追求好看，只要求每一项都有出处：一个链接、一条命令、一段日志。

另一条线是读文档。每篇会带读者读项目里对应环节的真实文件：

| 篇 | 项目 | 文件 |
|---|---|---|
| 《读懂一个百万行的代码库》 | PyTorch | `CONTRIBUTING.md`（Codebase structure 一节）、`AGENTS.md`<br/>`test/` 与 `torch/testing/_internal/` 的组织 |
| ^^ | vLLM | `docs/contributing/README.md`、`docs/contributing/incremental_build.md`<br/>`tests/` 的组织 |
| 《找到切入点》 | PyTorch | `CONTRIBUTING.md`（Issue and PR Workflow 一节）<br/>`.github/ISSUE_TEMPLATE/`（`pt2-bug-report.yml`、`deprecation.yml`、`ci-sev.md`）<br/>`.github/labeler.yml`（按路径打标签）、`.github/label_to_label.yml`（由标签推标签）、`CODEOWNERS`（谁来 review）<br/>`pytorch/rfcs` 仓库的 `RFC-0000-template.md` |
| ^^ | vLLM | `docs/contributing/labels.md`、`.github/mergify.yml`（自动标签）<br/>`.github/ISSUE_TEMPLATE/`（`750-RFC.yml`、`450-ci-failure.yml`、`700-performance-discussion.yml`）<br/>`docs/contributing/ci/failures.md`、`docs/contributing/deprecation_policy.md`<br/>`benchmarks/kernels/`、`.buildkite/performance-benchmarks/`（性能） |
| 《做出一个能被合入的改动》 | PyTorch | `CONTRIBUTING.md`（Unit testing、Merging your Change、CI failure tips）、`AI_POLICY.md`、`AGENTS.md`<br/>`.github/PULL_REQUEST_TEMPLATE.md`、`.lintrunner.toml`<br/>`torch/testing/_internal/`（测试基类、装饰器与 `OpInfo`）<br/>`.github/pytorch-probot.yml`（有效的 ciflow 标签）、`.github/scripts/pr-sanity-check.sh`（1500 行上限）<br/>`.github/merge_rules.yaml`（谁的批准算数）、`.github/scripts/trymerge.py`（合入检查）、`RELEASE.md` |
| ^^ | vLLM | `docs/contributing/README.md`、`AGENTS.md`、`tests/AGENTS.md`<br/>`docs/contributing/agent-workflow.md`（AI PR 的必填项）、`.agents/skills/pr-checklist/SKILL.md`（提交前自查）<br/>`.github/PULL_REQUEST_TEMPLATE.md`、`.pre-commit-config.yaml`<br/>`.buildkite/ci_config.yaml`、`.buildkite/test_areas/`、`.github/mergify.yml`<br/>`.github/workflows/scripts/run_ci_command.py`（`/ci` 命令与授权）、`.buildkite/scripts/`（拉日志、重跑）、`docs/contributing/release_process.md` |
| 《两个真实 PR 的完整走读》 | 两个项目 | 两个 PR 各自改动的源码、测试、benchmark 文件，以及 PR 页面上的 CI 与 review 记录 |
| 《读懂一个新项目的贡献规则》 | SGLang | `docs/docs/developer_guide/contribution_guide.mdx`、`.github/MAINTAINER.md`（角色与合入流程）<br/>`.github/workflows/pr-gate.yml`、`.github/CI_PERMISSIONS.json`（谁能放行 CI）<br/>`.github/workflows/close-stale-prs.yml`（自动关闭的规则）、`.github/CODEOWNERS`<br/>`.claude/rules/unit-test-admission.md`（单元测试准入） |

Table: 文档阅读线：各篇要读的文件

## 前置要求与说明

### 前置要求

- 能读懂目标项目至少一个子系统的源码，在本地改出过能运行的东西——本系列讲怎么把它合进去，不讲怎么写出来；
- 熟练使用 git 与 GitHub：branch、rebase、interactive rebase、解决冲突、fork 工作流；
- 会用命令行工具阅读代码：ripgrep 或等价工具、clangd 或等价的 C++ 语言服务器、Python 调试器；
- 能读英文技术文档并用英文在 issue 和 PR 里写清楚一件事；
- 一个可用的开发环境：能从源码构建 PyTorch 或 vLLM（vLLM 的 Python 层开发可以借助预编译 wheel 免去 CUDA 编译）；性能相关的贡献需要一块 NVIDIA GPU。

不要求：

- 提过任何开源 PR；
- 了解 PyTorch 或 vLLM 的治理结构；
- 用过 `ghstack`、`spin`、`pre-commit`、Buildkite。

### 项目与版本基线

- **PyTorch v2.16.0**（2026-12-18 发布）、**vLLM v0.35.0**（2026-12-08 发布）、**SGLang v1.0.1**（2026-12-22 发布）。正文引用的文件路径与规则原文都取自这三个版本的源码树，个别只在 `main` 上的文件会在原处注明 commit。
- 推理类系列用的是 vLLM v0.35.0 依赖的 PyTorch v2.14.0，本系列不同：贡献流程在 v2.16.0 里已经大改，照旧版本的流程提 PR 会被自动关闭。
- 两个真实 PR 按合入当时的代码和规则讲，与现在不同的地方在原处说明。
- GitHub 上的动态信息（标签、issue、PR 的记录）在正文里随文注明查询日期，多数查询于 2026-12-30。
- 规则比源码变得快。动手前以目标项目当天 `main` 上的贡献指南和 PR 模板为准，本系列教的是怎样读懂它们，不是替代它们。

### 关于其他项目

NCCL、Megatron-LM、FlashAttention、Triton 等项目与这三个的差别集中在三处：

1. 有的由单一公司主导，开发主要在公司内部完成后再同步到公开仓库，外部贡献的空间不同；
2. 有的社区规模小，review 依赖少数几个人；
3. 有的没有独立的 RFC 流程，设计讨论直接发生在 issue 和 PR 里。

这些差异影响选题和对 review 周期的预期。它们的具体规则不在本系列展开，查法见[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html)。

## 章节目录

1. [读懂一个百万行的代码库](/reading-a-million-line-codebase.html)
2. [找到切入点：从 issue、RFC 到性能回归](/finding-your-entry-point-in-open-source.html)
3. [做出一个能被合入的改动](/landing-a-mergeable-change.html)
4. [两个真实 PR 的完整走读：PyTorch 与 vLLM](/two-real-prs-pytorch-and-vllm.html)
5. [读懂一个新项目的贡献规则：以 SGLang 为例](/reading-contribution-rules-of-a-new-project.html)
6. [系列总结与通关自测](/contributing-to-ai-infra-open-source-series-recap-and-self-test.html)

## 最终目标

读完这套系列之后，面对任何一个 AI-Infra 开源项目——PyTorch、vLLM，或者一个从未接触过的新项目——读者应该能够回答：

| 你当时的问题 | 去哪一篇 | 在那一篇里找什么 |
|---|---|---|
| 这个仓库怎么组织、从哪里开始读？ | [《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html) | 目录地图与入口点 |
| 这段代码为什么是这样？ | ^^ | 测试即文档、`git log` 即注释 |
| maintainer 现在最想要什么？ | [《找到切入点》](/finding-your-entry-point-in-open-source.html) | 标签、RFC、roadmap、CI 看板 |
| 有人在做同样的事吗？已经修好了吗？ | ^^ | 查重的顺序与命令 |
| 这个改动要不要先讨论？ | ^^ | 规模与风险的判断、RFC 门槛 |
| reviewer 十分钟内能确认它正确吗？ | [《做出一个能被合入的改动》](/landing-a-mergeable-change.html) | 最小 diff、测试、benchmark、描述 |
| CI 红了是自己的问题吗？ | ^^ | CI 矩阵与日志判断表 |
| review 三周没动，怎么办？ | ^^ | review 文化与两个项目的时间承诺 |
| 用了 AI 辅助，该怎么声明？ | ^^ | 两个项目的政策对照 |
| 一个真实的 PR 从头到尾长什么样？ | [《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html) | 两个走读与两条时间线 |
| 换一个项目，规则去哪里查？ | [《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html) | 七个问题、规则文件、规则卡 |

Table: 从你当时的问题查到篇目

目标是三种能力：

1. **阅读能力**：进入一个陌生的百万行项目，在有限时间内定位到与问题相关的代码、测试和历史；
2. **判断能力**：从大量 issue、RFC 和 CI 信号里识别出上游真正需要、自己能做、不与他人重复的工作；
3. **交付能力**：以目标项目的规范完成一个改动——diff、测试、数据、描述、CI、review——并把它合入上游。

这套能力不属于任何一层，却决定了每一层的技术能力最终能否转化为对项目的实际贡献。

[^q0]: 分三步。**读懂**：从一个报错或一个符号出发，用目录地图、登记表、测试和历史定位到具体的函数，只读路径上的代码。**找到**：去读 maintainer 已经写出的需求，也就是 issue 标签、RFC、roadmap，再加上 CI 失败、性能回归、成体系的缺口，动手前查重。**做出**：一个 PR 只做一件事，带测试，性能改动带数字，描述说清动机与验证，先过本地 lint，CI 红了先自己归因，没人看就点名问一位 reviewer。换一个项目，步骤不变，规则要重新查。
[^q1]: 能。[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)用引言的 `torch.logaddexp` 案例走一遍两小时流程，追到 `aten/src/ATen/native/cuda/LogAddExpKernel.cu`，并从历史得出「已在 v2.10.0 修复」的结论。详见[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html#八两小时定位流程)。
[^q2]: 靠有目标的检索：提取报错里的符号 → 用地图判断在哪一层 → `rg` → 找登记表（PyTorch 的 `native_functions.yaml`，vLLM 的 `pyproject.toml`）→ 沿链追到实现 → 认出生成代码 → 读测试（测试是规格）→ 读历史。构建只为打通工具链，可选、放最后。详见[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html#八两小时定位流程)。
[^q3]: maintainer 已经决定要做、写清了要什么、自己没时间做的事：PyTorch 里是带 `actionable` 的 issue，打标的 maintainer 愿意 review；vLLM 里是 `help wanted`、Job Board 和 roadmap 里没人勾选的项。另有几类没有写成任务的稳定需求：CI 失败、带数字的性能回归、成体系的文档与测试缺口。详见[《找到切入点》](/finding-your-entry-point-in-open-source.html#二标签maintainer-表达想要什么的主渠道)。
[^q4]: 动手前核对几个信号：是不是已经修好、有没有人在做、标签状态（PyTorch 没有 `actionable` 的先别写 PR）、maintainer 最后一条评论、规模有没有越过 RFC 门槛（vLLM 是超过 500 行的架构改动）、手上硬件能否复现、项目明确不收什么（单个 typo）。详见[《找到切入点》](/finding-your-entry-point-in-open-source.html#八先讨论再动手以及查重)。
[^q5]: 四件事：改了什么、是不是只改了这一件事；为什么改、怎么验证的；怎么证明它对、以后怎么防回归；有没有把别的东西弄坏。详见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html#十三回答核心问题reviewer-的十分钟)。
[^q6]: diff 回答「改了什么、是不是只改了一件事」；描述回答「为什么改、怎么验证的」；测试回答「怎么证明对、怎么防回归」；CI 状态回答「有没有弄坏别的」。两个项目各用自己的规则保证每一格有东西：PyTorch 有 1500 行上限、关联 issue 和必过检查，vLLM 有 500 行的 RFC 线、三栏描述和 `/ci run`。详见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html#十三回答核心问题reviewer-的十分钟)。
[^q7]: 都不在写代码上。PyTorch #185344 的时间在数据和验证：开 PR 前约 27 天推断在采 benchmark，PR 开着的 5 天里约 4 天在补测。vLLM #47272 的时间在等待：PR 开着的 49 天 18 小时里，约 40 天等 review，约 9 天等作者 rebase。详见[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html#五核心问题时间去了哪里)。
[^q8]: 可以省的：vLLM 那边 47 天没有点名问过人、冲突放了 9 天、一轮本可以避免大半失败的 CI。正常成本：PyTorch 的数据与补测，没有它性能规则没法批准；vLLM 的完整 CI 要等 maintainer 放行，这是 GPU 预算决定的。详见[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html#五核心问题时间去了哪里)。
[^q9]: 七件事：大改动要不要先讨论、测试要什么、本地跑什么、PR 怎么写、谁能触发 CI、谁批准谁合入、AI 怎么用。每件事都要找到出处。详见[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html#二先列七个问题)。
[^q10]: 先满足机器检查的条件；没有机器检查的，照最近合入的外部 PR 的做法；做法也不一致，以 `main` 上较新的文字为准；还不清楚，就在 PR 里问负责这个模块的人。详见[《读懂一个新项目的贡献规则》](/reading-contribution-rules-of-a-new-project.html#六文字和实际不一致时听谁的)。
