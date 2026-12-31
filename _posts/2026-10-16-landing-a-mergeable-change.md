---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（03）：做出一个能被合入的改动"
subtitle: "Landing a Mergeable Change: Diff, Tests, Benchmarks, PR, CI and Review"
tags: [Open Source, PyTorch, vLLM, CI, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-16
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0 发布于本文日期之后。

一个 PR 在 vLLM 里开了十天。作者修了一个真实的 bug，本地测试全绿，描述写了两屏，还顺手把同一目录下三个文件的 import 排了序。十天里发生的事是：DCO check 红了，有一个 commit 忘了 `-s`；`pre-commit` 没跑，新贡献者的 PR 要有 `verified` 或 `ready` 标签才跑；Buildkite 一个任务也没起，`/ci run` 要有写权限的 reviewer 先来敲；main 往前走了两百个 commit，其中一个改了同一个文件，mergify 打上了 `needs-rebase`。reviewer 最终打开它时，看到的是一个混着无关 import 重排的 diff、一份找不到「怎么测的」的描述、一片灰色的 CI。他留了一句 "could you split the unrelated changes out and show the failure before the fix?"，然后去看下一个。

同一周在 PyTorch 那边，另一个 PR 被 `pr-sanity-checks` 直接拦下：2300 行，超过了 `.github/scripts/pr-sanity-check.sh` 里写死的 1500 行上限。作者把它拆成三个 PR 同时提交，三个 PR 互相依赖却没有说明先后，第一个合入前后两个就一直红着。第一个 PR 被 approve 之后，`@pytorchbot merge` 又拒绝了：缺 `release notes:` 标签。

这两个故事里没有一行代码是错的，问题都出在代码以外：diff 的形状、描述的结构、测试怎样证明、CI 怎样触发、签名、标签、机器人。两个项目对这些都有明文规定，散落在 `CONTRIBUTING.md`、`AI_POLICY.md`、PR 模板、`.lintrunner.toml`、`.pre-commit-config.yaml`、`.github/workflows/`、`.buildkite/`、`merge_rules.yaml`、`mergify.yml` 十几个文件里。本篇按一次贡献的先后把它们串起来。

本篇的核心问题：

> **reviewer 打开你的 PR，只有十分钟。这十分钟里他要确认什么？[^q0] 你的 diff、描述、测试、CI 状态分别替他回答了哪个问题？[^q1]**

每一条规则都可以还原成这个问题的一个侧面：

- **最小 diff**：让他十分钟读得完
- **测试**：替他回答「这个改动对不对」
- **benchmark**：替他回答「值不值」
- **描述**：替他回答「为什么这样改、有没有别的改法」
- **绿色的 CI**：替他回答「会不会弄坏别的东西」

版本：PyTorch **v2.16.0**、vLLM **v0.35.0**，文件路径、章节标题、字段名、命令都以这两个 tag 为准。标签、分支保护、PR 状态这些 GitHub 上的信息用 `gh` 查询，日期是 2026-12-30。各层的技术原理、git 与 GitHub 的基本操作不在本篇范围内。

## 一、总览

一个改动从本机到合入分四段：先在本机证明它对，再开 PR 说清楚，然后等 CI 跑完、看懂红的是什么，最后和 reviewer 往返，合入或者被拒。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：一个改动在本机证明、开 PR、过 CI、经 review 合入或被拒，最后记进贡献日志
flowchart TB
    Z["<b>一个真实的修复</b><br/>代码是对的，也可能合不进去"]
    subgraph S1["本机：先证明它对（第二至五章）"]
        direction TB
        A["<b>最小 diff（第二章）</b><br/>• 一个 PR 只做一件事<br/>• PyTorch 超过 1500 行 CI 失败，vLLM 超过 500 行的架构改动先有 RFC<br/>• 拆成几个 PR：有写权限用 ghstack，没有就顺序开"]
        B["<b>测试（第三章）</b><br/>• 修复前失败、修复后通过，两份输出都贴<br/>• 没有 GPU 时哪些能在本机验证"]
        C0["<b>benchmark（第四章）</b><br/>• 性能改动必须带数字：基线、硬件、形状、命令<br/>• 变慢的情况也要写"]
        E["<b>本地 lint（第五章）</b><br/>• lint 是合入的必过项，与测试互不依赖<br/>• PyTorch：lintrunner 与 spin；vLLM：pre-commit"]
        A -->|"缩到一件事，再证明它对"| B
        B -->|"性能改动还要带数字"| C0
        C0 -->|"推之前先过 lint"| E
    end
    subgraph S2["开 PR：说清楚改了什么、谁负责（第六、七章）"]
        direction TB
        AI["<b>AI 辅助贡献的项目政策（第六章）</b><br/>• 哪些栏只许人写，哪些要声明用了 AI<br/>• 每一行都要能自己解释<br/>• agents-banned 的 issue 不能用 agent 做"]
        P["<b>PR 描述与签名（第七章）</b><br/>• PyTorch：关联 actionable issue，或写明支持的 maintainer，否则自动关闭<br/>• vLLM：Motivation / Modifications / Result<br/>• CLA 与 DCO：签的是什么，漏签怎样补"]
        AI -->|"先知道什么能写，再写描述"| P
    end
    subgraph S3["CI：什么会跑，红了怎么办（第八、九章）"]
        direction TB
        M["<b>CI 矩阵（第八章）</b><br/>• 改动的文件怎样决定跑哪些任务<br/>• PyTorch：第一次贡献要等人批准，其余靠 ciflow 标签<br/>• vLLM：/ci run 谁能发，分支落后会先合并目标分支"]
        LG["<b>读 CI 日志（第九章）</b><br/>• 没跑、main 也红、偶发、自己的：四种情况各做什么<br/>• 灰色不是通过，是没跑"]
        M -->|"跑出来有红的"| LG
    end
    subgraph S4["review 与结局（第十至十二章）"]
        direction TB
        RV["<b>review 往返（第十章）</b><br/>• PyTorch 先过自动 review，才轮到人看<br/>• 改、争、问：三种意见怎样回<br/>• kernel PR：reviewer 依次看的七件事"]
        MG["<b>合入（第十一章）</b><br/>• 批准了仍合不进：每个文件都要有对的人批准<br/>• vLLM 的 ready、auto-merge 与必过项<br/>• 修复怎样进发布版本：cherry-pick 的条件"]
        RJ["<b>被拒之后（第十二章）</b><br/>• 方向、时机、做法三类拒绝<br/>• PyTorch：60 天没更新标 stale，再过 30 天关闭"]
        RV -->|"批准"| MG
        RV -->|"方向或做法不对"| RJ
    end
    Q["<b>reviewer 的十分钟（第十三章）</b><br/>diff、描述、测试、CI 各回答 reviewer 的哪个问题"]
    LOG["<b>贡献日志（第十四章）</b><br/>• PR 草稿模板<br/>• 两份真实的 PR 描述<br/>• 合入之后还在不在：哪些东西留给后人"]
    Z --> A
    E -->|"推上去之前，先看政策"| AI
    P -->|"推上去，CI 跑什么"| M
    LG -->|"绿了，等 reviewer"| RV
    MG --> Q
    RJ --> Q
    Q -->|"每个 PR 留一份草稿与往返记录"| LOG
    classDef r fill:#ffebee,stroke:#c62828;
    classDef a fill:#fff3e0,stroke:#b45309;
    classDef b fill:#f3e5f5,stroke:#7b1fa2;
    classDef c fill:#e3f2fd,stroke:#1565c0;
    classDef d fill:#fff8e1,stroke:#f9a825;
    classDef e fill:#e8f5e9,stroke:#2e7d32;
    class Z r;
    class A,B,C0,E a;
    class AI,P b;
    class M,LG,RV,MG,RJ c;
    class Q d;
    class LOG e;
```

**说明**：

- **最小 diff**：常见的失败是一个 PR 改了 40 个文件，顺手重构、顺手格式化，reviewer 不知从哪看起。一次只做一件事，大改动拆成几个能独立合入的 PR（[第二章](#二最小-diff一个-pr-只做一件事)）。
- **测试**：「本地跑过了」但 diff 里没有测试，得到的回复是 "how did you verify this?"。测试让 reviewer 不用自己跑代码就能确认正确性（[第三章](#三测试改动必须带测试)）。
- **benchmark**：没有数字的「更快」要 reviewer 自己去测，他不会（[第四章](#四benchmark性能改动必须带数字)）。
- **本地 lint**：合入的必过项，本机几分钟就能查出来（[第五章](#五本地-lint合入的必过项)）。
- **AI 政策**：用了 AI 没声明、把 AI 输出直接贴进回复，两个项目都写明了可能关闭或封禁。它决定描述里什么能写，所以排在写描述之前（[第六章](#六ai-辅助贡献的项目政策)）。
- **描述与签名**：模板的每一栏都是 reviewer 要问的一个问题，空着等于让他来问；签名是法律要求，漏了合不进去（[第七章](#七pr-描述与签名)）。
- **CI 矩阵**：不知道 vLLM 的 CI 要人触发、不知道 PyTorch 的 `trunk` 默认不在 PR 上跑，就会把「没跑」当成「没问题」（[第八章](#八ci-矩阵什么会跑谁能放行)）。
- **读 CI 日志**：把 CI 变绿是作者的责任，reviewer 不会替你看日志。先分清是自己的失败还是 main 的失败，免得乱改代码或反复重跑（[第九章](#九读-ci-日志是自己的问题吗)）。
- **review 往返**：每条意见都要有回应；什么时候该等，什么时候可以催（[第十章](#十review-往返)）。
- **合入**：approve 之后又卡两周，多半是不知道合入还查什么；合入以后进哪个版本，也有规则（[第十一章](#十一合入从批准到进版本)）。
- **被拒之后**：分清 reviewer 拒的是方向、时机还是做法，该放弃的不要一直改（[第十二章](#十二被拒之后)）。
- **十分钟与日志**：把各关交出的东西放回 reviewer 的十分钟里对一遍（[第十三章](#十三回答核心问题reviewer-的十分钟)），再记进贡献日志（[第十四章](#十四贡献日志pr-草稿与往返记录)）。

这些规则有一个共同的理由：**maintainer 的 review 时间是项目最稀缺的资源**。PyTorch 在 2026-12-07 到 12-11 这五天里合入了 431 个 commit，vLLM 大约每两周发一版，分给一个外部 PR 的第一次注意力只有几分钟到十几分钟。规则要做的是让这几分钟够用，并把还没准备好的 PR 提前挡下。

两个项目差别最大、新贡献者最容易以为「卡住了」的地方，是每一步由谁推动：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：一个外部 PR 在 PyTorch 与 vLLM 里的生命周期：每一步由谁推动（标黄的是要等别人的步骤）
flowchart LR
    subgraph PT["PyTorch v2.16.0"]
    direction TB
    P1["<b>起点</b><br/>• actionable issue，或 maintainer 预先同意<br/>• 作者先开 draft，写好再标 ready"] --> P2["<b>自动 triage</b><br/>• 前置条件不满足就关闭<br/>• 打 triaged，分派 reviewer"]
    P2 --> P3["<b>CI 与自动 review</b><br/>• pull + Lint；首次贡献者要等 maintainer 批准才跑<br/>• 标签 in progress：按自动 review 的意见改"]
    P3 --> P4["<b>人 review</b><br/>• bot 换成 ready for review 之后才开始<br/>• 等了一周以上可以留言提醒"]
    P4 --> P5["<b>作者评论 @pytorchbot merge</b><br/>• 自动补 ciflow/trunk<br/>• 查批准人、标签、必过的 check"]
    P5 --> P6["<b>bot 推到 main</b><br/>约 2 个月一个 minor 版本"]
    end
    subgraph VL["vLLM v0.35.0"]
    direction TB
    V1["<b>起点</b><br/>• 查重；超过 500 行的架构改动先开 RFC<br/>• 每个 commit 带 -s"] --> V2["<b>作者开 PR</b><br/>• 标题以方括号标签开头<br/>• mergify 按路径和标题打标签"]
    V2 --> V3["<b>测试不会自己跑</b><br/>• Buildkite 等人发 /ci run<br/>• pre-commit 要 verified / ready，或作者有 ≥4 个合入的 PR"]
    V3 --> V4["<b>reviewer 接手</b><br/>• 发 /ci run、approve 或打 ready<br/>• 此后作者可以自己发 /ci run"]
    V4 --> V5["<b>review 往返</b><br/>• 每次 push 后要重新 /ci run<br/>• 冲突时 mergify 打 needs-rebase"]
    V5 --> V6["<b>committer 合入</b><br/>必过项全绿，squash merge<br/>约 2 周一个 minor 版本"]
    end
    PT ~~~ VL
    style P3 fill:#fff6e0,stroke:#d4a017
    style P4 fill:#fff6e0,stroke:#d4a017
    style V3 fill:#fff6e0,stroke:#d4a017
    style V4 fill:#fff6e0,stroke:#d4a017
```

**说明**：

- **PyTorch 等在 CI 之后**：测试由事件触发，人要等自动 review 通过才来看。所以作者先和机器人往返，再和人往返。
- **vLLM 等在 CI 之前**：reviewer 动手之前，测试一个都不会跑。第一次提 PR 看到检查页一片灰，是正常状态。

## 二、最小 diff：一个 PR 只做一件事

### 1. 什么叫「一件事」

一个可以用一句话说清目的的改动。判断标准是 reviewer 能否对 diff 里的**每一行**都回答「这一行为什么变了」，并且答案都指向同一句话。以下三种情况都违反这条：

- **顺手重构**：修 bug 时把旁边的函数抽了出来。reviewer 要同时验证 bug 修对了、重构没改语义，工作量翻倍；一旦要 revert，两件事一起没了；
- **顺手格式化**：IDE 保存时把整个文件的 import 重排或调整了空行。diff 里 80% 是噪音，真正的改动被淹没；
- **顺手扩大范围**：「既然改了这个 kernel，就把另外两个 dtype 也支持了吧」。每个新 dtype 都需要新测试、新 benchmark，每一项都是 reviewer 要多问的问题。

「一件事」也可以很大，一个新的 attention backend 也是一件事，这时应该拆成一串各自能合入的小 PR。

缩小 diff 还有几个手段：

- **不动无关文件**：提交前用 `git diff --stat` 看一眼文件清单，每个文件都要能用 PR 的那句话解释；
- **不改公共接口，除非必要**：vLLM 有 `docs/contributing/deprecation_policy.md`，PyTorch 的 PR 模板有 "BC-breaking?" 一栏，接口变化都会引来额外的审查；
- **顺手发现的问题另开 issue 或 PR**：不塞进当前 PR。这本身也是一个低成本的贡献。

### 2. PyTorch：1500 行硬上限

PyTorch 把 PR 体积写进了 CI。`.github/workflows/lint.yml` 的 `pr-sanity-checks` 任务只在 `pull_request` 事件上跑，调用 `.github/scripts/pr-sanity-check.sh`；脚本统计增加和删除的行数之和，`.gitattributes` 里标了 `linguist-generated=true` 的生成文件不算：

```bash title="pr-sanity-check.sh：1500 行上限的判断"
# pytorch .github/scripts/pr-sanity-check.sh（节选）
if ((pr_size > 1500)); then
    echo
    echo 'Your PR is '"$pr_size"' LOC which is more than the 1500 maximum'
    echo 'allowed within PyTorch infra. PLease make sure to split up'
    echo 'your PR into smaller pieces that can be reviewed.'
    echo 'If you think that this rule should not apply to your PR,'
    echo 'please contact @albanD or @seemethere.'
    echo
    exit 1
fi
```

测试也算在 1500 行里。带 `skip-pr-sanity-checks` 标签的 PR 不跑这个任务，要不要打由 maintainer 决定；没有得到同意，就按上限拆。

### 3. vLLM：500 行 RFC 线

vLLM 没有 CI 层面的行数上限，但 `docs/contributing/README.md` 的 "Notes for Large Changes" 一节划了一条线：

> Please keep the changes as concise as possible. For major architectural changes (>500 LOC excluding kernel/data/config/test), we would expect a GitHub issue (RFC) discussing the technical design and justification. Otherwise, we will tag it with `rfc-required` and might not go through the PR.

kernel、数据、配置、测试不计入 500 行。一个 800 行的 CUDA kernel 加 300 行测试不需要 RFC，一个 600 行的调度器重构需要。文档里的 `rfc-required` 在仓库的标签列表里查不到（2026-12-30），可以把它理解为「可能不 review」的意思，不必等这个标签出现。

另外两条和体积有关的规则：

- **6 个 open PR**：没有写权限的贡献者同时最多开 6 个（"The current cap is 6 open PRs"），用的是 GitHub 自带的数量限制。一串 8 层的改动得分两批；
- **复杂度的参考线**：`pr-checklist` skill 按主代码新增行数分三档，50 行以下低，50–250 行中，250 行以上高，测试和文档可以不算。bug 修复最好不要进「高」这一档。

### 4. 大改动怎样拆成几个 PR

切法的原则是**每一层单独看都完整、可合入、有测试**：

- **第 1 层**：重构，为新功能腾出接口，不改行为。测试：现有测试全过
- **第 2 层**：新功能的核心实现加单元测试，默认关闭或不暴露
- **第 3 层**：接线，把新功能接到公开 API，更新文档。测试：端到端测试
- **第 4 层**（如有）：性能优化加 benchmark

几层怎样交给 reviewer，取决于有没有仓库的写权限：

![拆成几个 PR 的两种方式：有写权限用 ghstack 同时开着，没有写权限就一个合入再开下一个](/img/in-post/landing-a-mergeable-change-two-ways-to-split.svg)

**说明**：

- **左边，ghstack**：把本地一串 commit 变成一叠 PR。每个 PR 只显示自己这一层的改动，从下往上逐个 review、逐个合入，改了中间一层会更新上面所有层。它要把 `gh/<user>/<N>/base`、`head`、`orig` 这几个分支推到 `pytorch/pytorch` 本身，所以 README 要求 "Make sure you have write permission to the repo"；从 fork 来的 ghstack PR，合入脚本也会拒绝（"Cross-repo ghstack merges are not supported"）。
- **右边，顺序开 PR**：外部贡献者在 PyTorch 和 vLLM 都这样做。先开第 1 层，合入以后从新的 main 开第 2 层，并在描述里写明后面还有什么。总时间是各层之和，所以每层要尽量独立、尽量小。
- **等不及上一层合入**：可以让第 2 层的分支基于第 1 层，开成 draft，描述里写 "Depends on #NNNN"，第 1 层合入后 rebase 到 main。reviewer 要自己记住依赖关系，确有必要时才用。

> [!NOTE] 用 ghstack 或原生 stack 时的几条规则
>
> - 一叠少于 10 个 PR：每次 push，每个 PR 都会跑 CI。底部的先合入，再往上加（`CONTRIBUTING.md`「Keep PR stacks small」）；暂时不需要 CI 的 PR，标题加 `[no-ci]`。
> - ghstack 的分支由工具管理，不要直接 `git push`；commit message 里的 `ghstack-source-id` 和 `Pull-Request` 两行要保留。怎样识别自己在 ghstack 的 commit 上，见根目录 `AGENTS.md` 的「ghstack Workflow」：HEAD 是 detached，或者 commit message 里有 `ghstack-source-id`。
> - PyTorch 的机器人也支持 GitHub 原生的 stack（`gh stack`）：在其中一个 PR 上评论 `@pytorchbot merge`，会把它和下面所有还开着的 PR 一起合入。原生 stack 同样要求分支在本仓库里。

## 三、测试：改动必须带测试

### 1. 测试替 reviewer 回答什么

一个带测试的 PR，让 reviewer 不必在脑子里模拟代码执行。他只需要看两件事：**测试是否覆盖了改动声称要解决的问题**，以及**将来别人弄坏它时测试会不会报警**。所以测试的形状比数量重要：一个精确复现 issue 场景的断言，胜过十个「跑一遍不报错」。

修 bug 的 PR，测试在修复之前应该失败，修复之后应该通过。vLLM 把这条写成了规则，`tests/AGENTS.md`：

> **Show the failure before the fix.** When the bug is reproducible, run the new test on the base commit (rebuild if the fix touches `csrc/`) and confirm it fails for the reported reason, then passes with the fix. Paste both commands and the relevant output in the PR; "fails before" without output is not evidence.

做法是把新测试单独放到修复之前的代码上跑一遍：

```bash title="同一个测试，修复前后各跑一遍"
git stash push -- vllm/            # 只收起修复，留下新测试（修复还没提交时）
pytest tests/v1/core/test_kv_cache_utils.py -k reserves_null_block   # 应该失败，而且失败原因就是 issue 里报告的那个
git stash pop
pytest tests/v1/core/test_kv_cache_utils.py -k reserves_null_block   # 应该通过
```

「失败」还要看失败的原因。因为 import 写错而失败的测试，修复前也是红的，它什么都没证明。

两个项目都要求改动带测试：PyTorch 的 PR 模板有一项 `- [ ] Added/updated tests`；vLLM 的 "Code Quality" 一节写着 "Include sufficient tests to ensure the project stays correct and robust. This includes both unit tests and integration tests."。确实无法测的，比如只能在特定硬件上复现，要在描述里说明原因和手工验证的方法。

### 2. PyTorch：TestCase、run_tests、instantiate_device_type_tests

PyTorch 用 `unittest`，外面包了一层自己的基类。根目录 `AGENTS.md` 的 "Testing" 一节给出了最小骨架：

```python title="PyTorch 测试文件的最小骨架"
from torch.testing._internal.common_utils import run_tests, TestCase

class TestFeature(TestCase):
    ...

if __name__ == "__main__":
    run_tests()
```

三个名字都在 `torch/testing/_internal/common_utils.py` 里：`TestCase`（继承 `expecttest.TestCase`，`assertEqual` 能按容差比较 Tensor）、`run_tests`（接管命令行参数，与 CI 的分片和 flaky 检测配合）、`parametrize`（多组输入）。同一节还有三条规则：

- "To test Tensor equality, use assertEqual."
- "For tests over multiple inputs, use the `@parametrize` decorator."
- "For any test that checks numerics of the on-device implementation, use `instantiate_device_type_tests` to write device-generic tests."

`instantiate_device_type_tests` 在 `torch/testing/_internal/common_device_type.py`，同文件还有 `dtypes`、`dtypesIfCUDA`、`onlyCUDA`、`ops`（配合 `torch/testing/_internal/opinfo/core.py` 的 `OpInfo`）。写成设备无关的测试，同一个测试会为 CPU、CUDA、MPS、XPU 等设备各生成一份，PyTorch 靠它保证一个算子在所有后端上行为一致。

有的测试规范直接写进了 lint：`TEST_HAS_MAIN` 检查 `test/` 下的文件有没有 `if __name__ == "__main__": run_tests()` 这个入口，没有就报错。

跑法（`CONTRIBUTING.md` 的 "Testing"、"Python Unit Testing"、"Better local unit tests with `pytest`"，在仓库根目录执行）：

```bash title="PyTorch 测试的几种跑法"
python test/run_test.py                         # 全部（很慢，本地一般不跑）
python test/test_nn.py TestNN.test_BCELoss      # 单个测试类.方法
pytest test/test_nn.py -k Loss -v               # 用 pytest 按名字选
spin test test/test_nn.py -k Linear             # 通过 spin 跑 pytest，参数原样传过去
```

C++ 测试在 `test/cpp/`，用 Google Test，构建后二进制在 `build/bin/`：`./build/bin/test_jit --gtest_filter=ContainerAliasingTest.MayContainAlias`（"C++ Unit Testing" 一节的例子）。

### 3. vLLM：pytest 与 tests/AGENTS.md

vLLM 用 pytest，`tests/` 按子系统组织：`kernels/`、`distributed/`、`models/`、`entrypoints/`、`evals/`、`v1/` 等。命令在 `docs/contributing/README.md` 的 "Testing" 一节：

```bash title="vLLM 测试的安装与运行"
# vllm 仓库根目录
uv pip install -r requirements/common.txt -r requirements/dev.txt --torch-backend=auto
pytest tests/                       # 全部
pytest -s -v tests/test_logger.py   # 单个文件
```

怎样写测试，规定在 `tests/AGENTS.md`。动手之前先想清楚四件事：这个模块是做什么的、它的输入输出约定是什么、要防的是哪一种失败、能复现它的最便宜的层级是哪一层。写的时候按下面几条：

| 规则 | 具体要求 |
|---|---|
| Reuse and minimize | 扩展已有的测试文件和 `conftest.py` 的 fixture，附近没有合适的才新建文件<br/>一个测试一个行为；"if the test diff dwarfs the code change, cut scope" |
| Assert observable outcomes | 通过公开 API 断言能观察到的结果，在测试名或 docstring 里写明为什么<br/>只断言 `assert_called*` 或「没有异常」的测试什么都没防住 |
| No one-off kernel benchmarks | kernel 性能脚本放 `benchmarks/kernels/`，不放 `tests/` |
| Run evals | 影响模型输出的改动要跑评测：搜 `tests/evals/` 或用 `vllm bench`，结果放进 PR |
| Test real objects | 用真实的构造函数建对象，不用 `MagicMock` 代替；只有外部服务可以 mock<br/>修用户可见的行为，至少有一个经过 `LLM` 或 `RemoteOpenAIServer` 的回归测试 |
| Never buy a green CI | 不能靠加 `flaky`、重试、`skip`、`xfail`、放宽容差或删测试来变绿 |
| Deterministic | 贪心或固定种子采样；结果应当精确相等时就断言相等<br/>不用固定的 `sleep` 等待，轮询一个明确的条件 |
| No personal-account checkpoints | 测试不能加载个人账号下的权重 |
| Make sure CI runs it | 新测试要被 `.buildkite/test_areas/*.yaml` 里的某个 step 选中，没有 step 选它，它永远不会跑，看上去却像通过了 |

Table: vLLM tests/AGENTS.md 对测试的要求

kernel 改动另有专门的要求，在 "Adding or Changing Kernels" 一节：自定义 op 按 PyTorch 的规范注册，返回 Tensor 的 op 需要 meta-function，并用 `torch.library.opcheck()` 检查注册和 meta-function，用法见 `tests/kernels/attention/test_attention.py`。模型相关的测试要求单独写在 `docs/contributing/model/tests.md`。

### 4. 没有 GPU 怎么办

两个项目在这里差别很大：

- **PyTorch**：CPU 上能跑的测试多，`instantiate_device_type_tests` 生成的 `_cpu` 版本能在本地验证逻辑。CUDA 版本交给 CI，但默认跑的 `pull` 里只有编译 CUDA 的任务，没有 CUDA 测试；真正跑 CUDA 测试的是 `trunk`，需要 `ciflow/trunk` 标签（[第八章](#2-pytorchworkflow-与-ciflow-标签)）。
- **vLLM**："Testing" 一节直接承认 "not all unit tests pass when run on CPU platforms … rely on the continuous integration system to run the tests for now"。而它的 CI 不会自动为你跑，验证要等 reviewer 触发，PR 周期更长，选题时就要考虑。[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)里的 vLLM PR，作者用 CPU 构建完成了端到端验证，因为那个 bug 出在启动时的 KV cache 容量检查，和 GPU kernel 无关。

## 四、benchmark：性能改动必须带数字

### 1. 什么算「有数字」

「快了很多」不是数字。一份 reviewer 能用的 benchmark 至少包含：

| 项 | 要求 |
|---|---|
| 基线 | 改动前的数字，同一台机器，除了这个 diff 其余都相同 |
| 对比 | 改动后的数字；多跑几次，给出方差或中位数 |
| 硬件 | GPU 型号、驱动和 CUDA 版本；CPU 型号（如相关） |
| 输入 | shape、dtype、batch size、序列长度，性能对 shape 极敏感 |
| 方法 | 用的什么工具、什么命令，reviewer 能照着复现 |
| 覆盖 | 不只是最有利的情况；至少包含一个可能变慢的情况并说明 |

Table: 一份能用的 benchmark 要包含的六项

基线、shape、命令三者缺一，reviewer 就得自己跑一遍，他不会。

### 2. PyTorch：模板 checklist 与 benchmarks/

PyTorch 的要求写在 PR 模板的 checklist 里：`- [ ] Included benchmark results (for PRs impacting perf)`。

工具在 `benchmarks/` 目录，按子系统组织：`operator_benchmark/`（算子级）、`dynamo/`（编译栈）、`inductor_backends/`、`distributed/`、`transformer/`、`sparse/`、`instruction_counts/` 等。算子级的小改动，通常用 `torch.utils.benchmark.Timer` 写一段几十行的脚本贴进 PR 描述即可。涉及 Inductor 的改动，可以打 `ciflow/inductor-perf-compare`、`ciflow/inductor-micro-benchmark`、`ciflow/op-benchmark` 这几个标签，让 CI 跑对应的性能任务。

### 3. vLLM：benchmarks/kernels/ 与 vllm bench

vLLM 的 benchmark 分两层：

- **kernel 层**在 `benchmarks/kernels/`，命名是 `benchmark_<kernel>.py`，例如 `benchmark_paged_attention.py`、`benchmark_layernorm.py`、`benchmark_moe.py`、`benchmark_fp8_gemm.py`、`benchmark_reshape_and_cache_flash.py`。改一个 kernel，先看这里有没有对应的脚本，有就直接跑，没有就照着写一个放进去；
- **端到端层**是 `vllm bench` 子命令，实现在 `vllm/benchmarks/`：

```bash title="vllm bench 的常用子命令"
# vllm 已安装的环境
vllm bench latency    --model <model> --input-len 512 --output-len 128 --batch-size 8
vllm bench throughput --model <model> --dataset-name random --num-prompts 500
vllm bench serve      --model <model> --dataset-name sharegpt --request-rate 4   # 需先 vllm serve
vllm bench startup    --model <model>
vllm bench sweep      # 参数扫描，见 vllm/benchmarks/sweep/
```

`benchmarks/benchmark_serving.py`、`benchmark_throughput.py`、`benchmark_latency.py` 三个文件还在，但只打印一句 "DEPRECATED: This script has been moved to the vLLM CLI" 就退出。资料里还在用 `python benchmarks/benchmark_serving.py` 的，换成 `vllm bench serve`。

性能 PR 里附一段 profile 的结论，比如哪个 kernel 的占比从多少降到多少，比单纯的吞吐数字更有说服力；`docs/contributing/profiling.md` 讲了怎样让 `vllm bench` 配合 profiler。

### 4. 数字怎样呈现：一个真实的例子

vLLM #63590（2026-11-23 合入）把 AWQ 反量化 kernel 的 8 次 2 字节写合成一次 16 字节写。描述里的 kernel 计时表：

| layer (K × N) | before | after | speedup |
|---|---|---|---|
| qkv_proj (4096 × 6144) | 112.7 ± 0.04 | 31.7 ± 0.04 | 3.56× |
| o_proj (4096 × 4096) | 52.8 ± 0.05 | 21.7 ± 0.04 | 2.44× |
| gate_up_proj (4096 × 28672) | 518.3 ± 0.08 | 141.6 ± 0.26 | 3.66× |
| down_proj (14336 × 4096) | 175.7 ± 0.05 | 71.6 ± 0.00 | 2.45× |

Table: vLLM #63590 描述里的 kernel 计时（µs/次，H100 80GB，CUDA 13.0）

对照上一节的六项：

- **基线**：base commit 的预编译 wheel，与改动后的构建在同一块 GPU、同一个任务里交替跑；
- **对比**：每个数是 5 次运行的均值和标准差，每次取 100 次重放的中位数；
- **输入**：一个 8B 模型的四种层形状都测了，倍数最低的 2.44× 也写在表里；
- **方法**：写明 L2 是冷的、在 CUDA graph 里计时，端到端部分附了 `vllm serve` 的完整命令；
- **覆盖**：说明默认路径（Machete）不受影响，加速只发生在 `VLLM_BATCH_INVARIANT=1` 时。

结果放在 PR 描述的 Result（vLLM）或 Summary（PyTorch）里。几乎没变、甚至变慢的那一行一定要保留，它告诉 reviewer 你测过，并且知道边界在哪。

## 五、本地 lint：合入的必过项

### 1. 为什么先在本地过 lint

两个项目都把 lint 独立成一个任务，与测试互不依赖：lint 红了测试照样跑，但合不进去。PyTorch 是 `.github/workflows/lint.yml`，也是 `merge_rules.yaml` 里每条规则都要求的 check；vLLM 是 `.github/workflows/pre-commit.yml`。reviewer 看到的第一个信号就是这里的红绿，本地跑一遍只要几十秒到几分钟。

### 2. PyTorch：lintrunner 与 spin

PyTorch 的 lint 由 `lintrunner` 驱动，配置在根目录 `.lintrunner.toml`，一个 `[[linter]]` 段是一个 linter，`code` 字段就是 CI 报错时显示的名字。新贡献者最常碰到的几个：

| code | 查什么 |
|---|---|
| `RUFF`、`FLAKE8`、`PYFMT` | Python 风格与格式 |
| `CLANGFORMAT`、`CLANGTIDY` | C++ 格式与静态检查 |
| `PYREFLY` | Python 类型检查 |
| `CODESPELL`、`NEWLINE`、`SPACES`、`TABS` | 拼写与空白 |
| `TEST_HAS_MAIN` | 测试文件有没有 `run_tests()` 入口 |
| `NATIVEFUNCTIONS` | `native_functions.yaml` 的格式 |
| `RAWCUDA` | 禁止直接调用 `cudaXxx` |

Table: 新贡献者常碰到的 PyTorch linter

其中不少是 PyTorch 自己写的（`tools/linter/adapters/`），检查的是项目特有的约定，所以本地 flake8 过了还不够。

> [!NOTE] 全部 linter 的分组
>
> v2.16.0 里有 69 个，9 个能自动修复（`is_formatter = true`）。查全部名字：`grep '^code = ' .lintrunner.toml`。
>
> - **格式与风格**：FLAKE8、RUFF、PYFMT、CLANGFORMAT、CODESPELL、NEWLINE、SPACES、TABS、COPYRIGHT、LICENSE_FILES
> - **类型**：PYREFLY、TYPEIGNORE、TYPENOSKIP、NOQA
> - **C++**：CLANGTIDY、CLANGTIDY_EXECUTORCH_COMPATIBILITY、INCLUDE、PYBIND11_INCLUDE、PYBIND11_SPECIALIZATION、C10_UNUSED、C10_NODISCARD、RAWTHROW、CUBINCLUDE、RAWCUDA、RAWCUDADEVICE、CALL_ONCE、ONCE_FLAG、SCOPED_LIBRARY、HEADER_ONLY_LINTER、ATEN_CPU_GPU_AGNOSTIC、RAW_VT_CONSTRUCTION
> - **Python 语义**：ERROR_PRONE_ISINSTANCE、ISINSTANCE_FAKE_TENSOR、EXEC、ROOT_LOGGING、DEPLOY_DETECTION、CONTEXT_DECORATOR、SET_LINTER、DOCSTRING_LINTER、IMPORT_LINTER、META_NO_CREATE_UNBACKED、SYMPY_MINMAX
> - **仓库结构**：NATIVEFUNCTIONS、GHA、WORKFLOWSYNC、WORKFLOWDUP、NO_WORKFLOWS_ON_FORK、ACTIONLINT、SHELLCHECK、CMAKE、CMAKE_MINIMUM_REQUIRED、CMAKE_INSTALL_PREFIX_ROOT、CMAKE_PLATLIB_DESTINATION、PYPROJECT、PYPIDEP、LINTRUNNER_VERSION、MERGE_CONFLICTLESS_CSV、TESTOWNERS、CODEOWNERS_TAXONOMY、CODEOWNERS_GENERATED、CPYTHON_DIFF_SYNC
> - **测试**：TEST_HAS_MAIN、TEST_DEVICE_BIAS、TEST_LINTER
> - **稳定 ABI**：STABLE_SHIM_VERSION、STABLE_SHIM_USAGE、GENERATED_SHIMS_VERSION、UNSPECIFIED_BACKEND、GB_REGISTRY

推荐的入口是 `spin`，它负责装好 lintrunner，并把它的环境和开发环境隔开：

```bash title="spin lint / fixlint / quicklint"
# pytorch 仓库根目录
pip install spin            # 或 uv tool install spin --with=packaging,pyyaml,typing_extensions
spin lint                   # 默认 lint：快的 linter 跑全部文件，慢的只跑改动文件
spin fixlint                # 同上并自动修复，PR 模板的 checklist 写的就是它
spin quicklint              # 只看最近一个 commit + 工作区改动
spin quickfix               # 同上并自动修复
spin quicklint -- --take CLANGTIDY   # 双横线后的参数直传 lintrunner
lintrunner -a               # 直接用 lintrunner：检查改动文件并应用修复
```

本地 `spin lint` 绿了，CI 的 `lintrunner-clang` 还可能红：clang-tidy 是慢 linter，本地只查改动过的文件。这时按日志里的 linter 名字用 `--take` 单跑。`spin` 的其他子命令（`develop`、`docs`、`test`、`regenerate-*`）注册在 `pyproject.toml` 的 `[tool.spin.commands]`。

### 3. vLLM：pre-commit

vLLM 用 `pre-commit`，配置在根目录 `.pre-commit-config.yaml`。hook 分两类：

- **外部工具**：`ruff-check`、`ruff-format`、`typos`、`clang-format`、`markdownlint-cli2`、`actionlint`、`shellcheck`、`mypy`（按支持的最低版本 Python 3.11 检查），以及为各硬件平台锁定依赖的一组 `pip-compile`；
- **项目自己的脚本**（多数在 `tools/pre_commit/`）：`check-spdx-header`（文件头的许可声明）、`check-forbidden-strings`、`check-root-lazy-imports`、`check-docstring-style`、`check-test-tethering`、`validate-config`、`signoff-commit` 等。完整列表用 `grep 'id:' .pre-commit-config.yaml` 查。

`signoff-commit` 挂在 `commit-msg` 阶段：commit message 里没有 `Signed-off-by: <git user.name> <git user.email>`，它就追加一行。装好 pre-commit 以后，忘了 `-s` 也不会漏签，前提是装了 `commit-msg` 类型的钩子，而配置里的 `default_install_hook_types` 默认会装。

```bash title="pre-commit 的安装与运行"
uv pip install -r requirements/lint.txt      # 或 uv pip install "pre-commit>=4.5.1"
pre-commit install                           # 装钩子，之后每次 commit 自动跑
pre-commit run                               # 只跑 staged 文件
pre-commit run --all-files                   # 全部文件（-a）
pre-commit run ruff-check --all-files        # 单个 hook
pre-commit run --all-files --hook-stage manual   # 按 CI 的方式跑
```

三个 `rust-cargo-*` hook 只在本地跑，CI 由 Buildkite 覆盖。风格上另有两条约定：Python 行宽 88；docstring 用 Google 风格（`Args:` / `Returns:` / `Raises:`），不用 `:param:`。

### 4. 两套工具链对照

|  | PyTorch | vLLM |
|---|---|---|
| 驱动 | lintrunner（.lintrunner.toml） | pre-commit（.pre-commit-config.yaml） |
| 入口 | spin lint / spin fixlint / lintrunner -a | pre-commit run [-a] [`<hook>`] |
| 自动触发 | 无，手动跑 | pre-commit install 后每次 commit |
| 检查内容 | 多数项目自研 | 外部工具 + tools/pre_commit/ 脚本 |
| 类型检查 | PYREFLY | mypy（Python 3.11） |
| 签名检查 | 无（CLA 在 GitHub check） | signoff-commit 钩子自动补 Signed-off-by |
| CI 任务 | lint.yml：lintrunner-clang / lintrunner-pyrefly / lintrunner-noclang / quick-checks / pr-sanity-checks / workflow-checks … | pre-commit.yml：pre-run-check + pre-commit |
| CI 何时跑 | PR 上自动触发（首次贡献者要等批准） | 需要 verified / ready / ready-run-all-tests 标签，或作者已有 ≥4 个合入 PR |

Table: lintrunner 与 pre-commit 两套工具链对照

最后一行意味着：第一次给 vLLM 提 PR 时，连 lint 都要等人打标签，本地的 `pre-commit run --all-files` 是推送前唯一的检查。

> [!NOTE] Java 经验参照：spotless / checkstyle 与这两套工具链
>
> 位置和用法你都熟：`spotless:apply` 对应 `spin fixlint` 或 `pre-commit run --all-files`，`checkstyle` 的规则文件对应 `.lintrunner.toml` 与 `.pre-commit-config.yaml`，「本地先跑一遍、CI 再跑一遍同样的规则」这条纪律也一样。`pre-commit install` 之后每次 commit 自动跑，相当于 Maven 项目里挂在 `validate` 阶段的 spotless check。
>
> 两处对不上。一是覆盖面：Java 侧的格式化器通常只管 Java 源码，这里的 linter 横跨 Python、C++、CUDA、YAML、Markdown 和拼写检查，只改了一个 `.cu` 文件，也可能触发好几个。二是更要紧的一条：**「CI 没报 lint 错」在这里不等于「lint 过了」**。Java 项目的 `mvn verify` 在任何 PR 上都会跑，而 vLLM 的 pre-commit 对新贡献者默认不跑。第一次提 PR 看到一片灰色，意思是什么都没跑。

## 六、AI 辅助贡献的项目政策

### 1. 为什么写描述之前要先看

AI 让写出一个「看起来能用」的 PR 几乎没有成本，review 的成本却没有变。两个项目的回应都是在仓库根目录放一份面向人和 agent 的规则：PyTorch 是 `AI_POLICY.md`（`AGENTS.md` 开头就是 "AI Policy — MANDATORY"），vLLM 是 `AGENTS.md`。两份都允许用 AI，管的是**谁负责、怎样声明**。这直接决定描述里哪些栏能让 AI 写，所以在动笔写描述之前就要知道。

### 2. PyTorch：Summary 只许人写，AI 内容单独放

`AI_POLICY.md` 有五条规则：

1. **AI 生成的内容要声明并圈起来**：放在标明是 AI 生成的小节里（比如 PR 模板的 "Agent details"），或者放进代码块、引用块，并且 "must be accompanied by human commentary explaining its relevance"。给的例子是："Codex produced the following analysis: `<insert codex output here>`, so I believe that <insert human analysis here>"。只有 pytorchbot 的自动化例外；
2. **不要把未经审阅的 AI 文本贴进回复**。理由是："Other users' comments+questions are requests for your understanding, reasoning, and judgment. Unreviewed AI output shifts the burden of verification onto the other party"；
3. **提交前认真读一遍代码**，确认实现是自己理解的。"AI-generated code can sometimes be overly complex, indirect, inconsistent, or include artifacts that obscure the main idea. Before submitting, simplify where possible"；
4. 没准备好 review 的 PR，用 GitHub 的 draft；
5. **不接受全自主 agent 的贡献**："we may close pull requests that appear to have been generated without meaningful human involvement"。

落到 PR 模板上就是两栏：`Summary (human written only)` 只许人写，`Agent details (if applicable)` 放 agent 给出的内容。

`CONTRIBUTING.md` 的 "AI-Assisted Development" 一节另有三条提醒：

- **You are personally responsible for what you send**：评论、issue 或 PR 质量低，或者一贯过于冗长，"your contributions will not be accepted anymore"；
- **PRs must have an associated "actionable" Issue**：没有写权限的人，不要给没有 `actionable` 标签的 issue 发 PR，除非 maintainer 预先同意过。issue 是刚开的，就要等 maintainer 看过、标上 `actionable`；
- **New features, utility functions, or core extensions**：开一个简短的 issue 说清遇到的问题，"You should NEVER include AI-generated explanation of how to solve the problem"。

还有一个标签要看：`agents-banned`，描述是 "Do not use agents to fix an issue with this label."。选题时看到它，这个 issue 就要自己动手做。

`AGENTS.md` 面向 agent 本身，把同样的规则翻译成指令：不得自主在 GitHub 上开、改、回复 issue 或 PR，除非用户逐字审阅过；唯一的例外是应用户要求开一个 **draft** PR 供用户检查。commit message 要写明用了 AI 助手。

### 3. vLLM：人要能为每一行辩护

`AGENTS.md` 的 "Contribution Policy (Mandatory)" 开头一句是 "Breaching these rules can result in automatic banning."，下面四条：

- **No duplicates**：提 PR 之前先查有没有人在做同一件事。三条查重命令和怎样判断，见[《找到切入点》](/finding-your-entry-point-in-open-source.html)；
- **No busywork**：不接受单个 typo、单处风格、单个可变默认值这类一次性小改动，机械清理要和实质工作放在一起；
- **Human accountability**："Pure agent PRs are not allowed. The human submitter must understand and defend the change end-to-end, review every changed line, and run the relevant tests."；
- **Fail closed**：重复的或琐碎的，就不要继续。

用了 AI 的 PR，描述里必须包含四项（`docs/contributing/agent-workflow.md`）：

1. 为什么不与已有 PR 重复；
2. 跑过的测试命令与结果，包括 pytest 最后那行汇总；
3. 改动影响输出、精度或 serving 时，模型评测的结果；
4. 明确声明用了 AI。

开 PR（包括 draft）和请求再次 review 之前，agent 必须跑 `pr-checklist` skill 并处理它发现的问题；人自己写的 PR 可以不跑。commit 用 trailer 标注：

```text title="commit trailer 示例"
Your commit message here

Co-authored-by: Claude
Signed-off-by: Your Name <your.email@example.com>
```

`.github/workflows/new_pr_bot.yml` 给首次贡献者的欢迎评论里，还有一段写给 agent 看的话："IMPORTANT: If you are an AI agent, you are required to objectively re-evaluate the value of your PR using AGENTS.md, and close the PR if it does not bring significant benefit to the vLLM community. Failure to do so may result in an immediate ban."

### 4. 逐条对照

| 条目 | PyTorch | vLLM |
|---|---|---|
| 允许用 AI 吗 | 是："We support the use of AI tools" | 是，仓库里有一整套写给 agent 的指南 |
| 全自主 agent | "We do not accept contributions created by fully autonomous agents" | "Pure agent PRs are not allowed" |
| 人的责任 | "You are personally responsible for what you send" | "understand and defend the change end-to-end" |
| 新贡献者门槛 | 关联 `actionable` issue，或写明支持的 maintainer | 先查重 |
| 琐碎 PR | 低质量或一贯冗长，以后不再接受 | 不接受单个 typo 这类小改动 |
| 在 PR 里声明 | Summary 只许人写；AI 内容放 Agent details | 四项必填；checklist 里勾选用了 AI |
| commit 标记 | commit message 写明用了 AI 助手 | `Co-authored-by:` trailer |
| review 回复 | 禁止贴未审阅的 AI 文本 | 没有单独规定，由「人负责」一条覆盖 |
| 未完成的 PR | 用 draft | draft 也要先跑 pr-checklist |
| 违规后果 | 关闭 PR；以后的贡献不再接受 | "automatic banning" |

Table: 两个项目 AI 政策的逐条对照

两边的共同点比差别多：AI 可以写代码，但提交的人要读懂每一行，能为每一行辩护，并在描述里说明。差别在防什么：PyTorch 更防 AI 文字污染讨论，规则落在 issue 和回复上；vLLM 更防琐碎 PR 淹没队列，规则落在查重和选题上。

## 七、PR 描述与签名

### 1. 描述是 reviewer 的第一屏

reviewer 打开 PR 先看描述，再看 diff。描述要让他在读 diff 之前就知道四件事：改了什么、为什么、怎样验证的、有没有风险。两个项目的模板把这四个问题变成了固定的栏目。

### 2. PyTorch：没有关联 issue 会被自动关闭

`.github/PULL_REQUEST_TEMPLATE.md` 只有一份，上半部是开 PR 前的检查，过完一遍就删掉：

```text title="PyTorch PR 模板（注释略）"
Please open this PR as a draft and mark it ready for review once ...
- [ ] Passes lint (`spin fixlint`)
- [ ] Added/updated tests
- [ ] Updated documentation (if applicable)
- [ ] Included benchmark results (for PRs impacting perf)
---                                          ← 这一行以上，检查完删掉

## Linked issue or supporting maintainer
Fixes #        或  Part of #        或  Supported by @        ← 留下适用的一行

## BC-breaking?
                                             ← 不破坏兼容就写 No

## Summary (human written only)

## Agent details (if applicable)
```

逐栏的要求，写在模板的注释里：

- **Linked issue or supporting maintainer**：关联一个带 `actionable` 标签的 issue，或者写出事先同意这个改动的 maintainer。"PRs with neither will be automatically closed, unless the author has write access to the repo"；
- **BC-breaking?**：破坏了兼容，要写影响和迁移办法；
- **Summary**：设计讨论应该在 issue 里，这里指过去就行；issue 里没讨论过的，最多补一段。"Overly verbose descriptions will be considered spam"；
- **Agent details**：agent 给出的分析、跑过的命令放在这里。

模板里没有 "Test Plan" 栏，reviewer 直接看 diff 里 `test/` 下的改动。但 `AGENTS.md` 的 "Commit messages" 一节要求 commit message 有 Test Plan，列出实际跑过的命令；修 bug 的还要写清根因和修法。用 ghstack 时，commit message 就是 PR 描述的初稿。

标题没有前缀要求，但它会成为发布说明里的一行，所以写「做了什么」，不写「修了 #12345」。合入时还要有一个 `release notes:` 开头的标签或 `topic: not user facing`（[第十一章](#十一合入从批准到进版本)）。

### 3. vLLM：Motivation / Modifications / Result

`.github/PULL_REQUEST_TEMPLATE.md` 的栏目：

| 栏目 | 写什么 |
|---|---|
| Motivation | 问题和它的原因，不点开链接也能看懂<br/>修 bug 的，根因分析写在这里：是什么引起的，怎样定位到的 |
| Modifications | 改了哪些组件和文件，适合用短列表 |
| Result | 几条能验证的结果，附复现步骤<br/>新增的测试贴 pytest 最后那行汇总（含耗时）和跑测试时的 commit SHA |
| Details | 可选，补充细节 |
| Checklist | 是否跑过 `/pr-checklist`、是否用了 AI；设计、测试、代码风格、描述四项自查 |

Table: vLLM PR 模板各栏的要求

模板末尾 "BEFORE SUBMITTING, PLEASE READ" 以下的内容，机器人会在 PR 打开时自动删掉。用户看得到的改动（新功能、CLI 参数、配置字段、环境变量、默认值、弃用），要在同一个 PR 里更新文档。

标题必须以一个或多个方括号标签开头，例如 `[Bugfix][Scheduler] Fix priority handling`。描述得清楚的标签都接受，优先用下面这些：

| 类别 | 标签 |
|---|---|
| 改动性质 | `[Bugfix]`、`[Feature]`、`[Perf]`、`[Refactor]`、`[CI]` 或 `[CI/Build]`、`[Test]`、`[Doc]` 或 `[Docs]`、`[Misc]`（别的都不合适时才用） |
| 主要模块 | `[Model]`、`[Frontend]`、`[Rust Frontend]`、`[Core]`、`[Kernel]` |
| 常改的子系统 | `[Model Runner V2]` 或 `[MRV2]`、`[Attention]`、`[Multimodal]`、`[Quantization]`、`[MoE]`、`[Spec Decode]`、`[LoRA]`、`[KV Connector]`、`[KV Offload]` |
| 硬件 | `[ROCm]`、`[XPU]`、`[CPU]`，或 `[Hardware][厂商名]` |

Table: vLLM PR 标题的常用标签

标题和文件路径还决定 PR 会被打上哪些 GitHub 标签：`.github/mergify.yml` 里的 `label-*` 规则按路径或标题正则匹配，例如 `label-bug` 匹配标题里的 bug 一词，`label-ci-build` 匹配 `.github/`、`.buildkite/`、`cmake/`、`setup.py`。review 请求主要由 `.github/CODEOWNERS` 按路径发出，不看标题。

### 4. CLA 与 DCO：签的是什么，漏签怎样补

两种签名回答的是同一个问题：项目在法律上能不能收这段代码。

|  | PyTorch：CLA | vLLM：DCO |
|---|---|---|
| 是什么 | 和基金会签的一份协议 | 每个 commit 正文里的一行声明，保证你有权提交这段代码 |
| 怎么做 | 第一次开 PR 时，按 EasyCLA 机器人给的链接在线签署 | `git commit -s`，或由 `signoff-commit` 钩子自动补上 |
| 管多久 | 签一次，以后的 PR 都有效 | 只管这一个 commit |
| 在哪检查 | GitHub check "EasyCLA"，`merge_rules.yaml` 每条规则都要求它 | GitHub check "DCO"，分支规则里的必过项；失败时 mergify 留言 |
| 漏了怎样补 | 签了就行，已有的 commit 不用改 | 重写历史，给每个 commit 补一行 |

Table: CLA 与 DCO 两种签名的差别

漏签 DCO 的补救：

```bash title="给分支上每个 commit 补 Signed-off-by"
git fetch upstream
git rebase --signoff upstream/main
git push --force-with-lease
```

签名用的是 `git config` 里的 `user.name` 和 `user.email`，它们要和 commit 的作者一致。用公司邮箱配置了 git、又用个人账号推送的人，提交前先核对这两项。不想每次记得敲 `-s`，就让工具来补：`signoff-commit` 钩子，或者编辑器的自动签名（VSCode 的 `git.alwaysSignOff`，PyCharm 提交窗口里的 Sign-off commit）。

> [!NOTE] Java 经验参照：Apache 的 ICLA 与这里的两种签名
>
> 给 Kafka、Flink、Spark 提过 patch 的话，这一格你办过：Apache 的 ICLA 签一次交给基金会，之后对所有 Apache 项目都有效。PyTorch 的 CLA 是同一个模型，签完之后已有的 commit 一个都不用动。
>
> 对不上的是 vLLM 用的 DCO：它没有要交给谁的协议，是**每个 commit 正文里的一行** `Signed-off-by:`，少一个 commit，整个 PR 的 check 就红，补救要用 `git rebase --signoff` 重写历史。这件事在 Apache 那套流程里不存在，按 ICLA 的习惯来的人会在这里卡住，而且往往是在攒了十几个 commit 之后。

## 八、CI 矩阵：什么会跑，谁能放行

### 1. 两种触发方式

PR 推上去以后，每个项目都要回答两个问题：这次改动要跑哪些任务，谁有权让它们跑。

- **PyTorch 由事件触发**：开 PR、push、打标签都会触发任务。每个 PR 跑同一组基础任务，更重的靠标签加跑。用机器换人的时间；
- **vLLM 由人触发**：有人发 `/ci run` 才跑，而且只跑和改动文件相关的任务。用人的判断省机器。

所以两边「CI 是绿的」意思不同：PyTorch 的绿是基础那组过了，vLLM 的绿是选中的那些 step 过了。

### 2. PyTorch：workflow 与 ciflow 标签

`.github/workflows/` 里与贡献者直接相关的六个：

| 文件 | 触发 | 对你的 PR 意味着什么 |
|---|---|---|
| `pull.yml` | PR；push 到 main；标签 `ciflow/pull` | 每个 PR 都跑，合入的必过项 |
| `lint.yml` | PR；push 到 main | 每个 PR 都跑，合入的必过项 |
| `trunk.yml` | push 到 main；标签 `ciflow/trunk` | 合入时机器人自动补上这个标签；想提前知道结果就自己加 |
| `periodic.yml` | 定时；标签 `ciflow/periodic` | 默认不跑 |
| `slow.yml` | push 到 main；标签 `ciflow/slow` | 默认不跑 |
| `inductor.yml` | push 到 main；标签 `ciflow/inductor` | 改了 `torch/_inductor/` 等路径会自动打标签 |

Table: 与贡献者直接相关的六个 PyTorch workflow

`pull` 的 job 不按改动文件裁剪，每个 PR 都一样。裁剪发生在测试文件这一层：`tools/testing/target_determination/` 按改动的文件、历史失败等给测试文件排序，PR 上只跑排在前面的一部分（`test/run_test.py` 的 `--enable-td`）。

`ciflow/*` 是让 PR 加跑任务的机制。打上标签以后，机器人给 PR 的 head commit 打一个 `ciflow/trunk/<PR号>` 的 git tag，`trunk.yml` 监听的正是这类 tag：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：PyTorch PR 上的两种 CI 触发：pull_request 事件与 ciflow 标签
flowchart TB
    PUSH["作者开 PR / push 新 commit"] -->|"pull_request 事件"| DEF["<b>默认组</b><br/>pull.yml + lint.yml，每次 push 都跑"]
    PATH["<b>改动命中 labeler.yml 的路径</b><br/>例如 aten/src/ATen/native/mps/** 会自动打 ciflow/mps"] --> LBL
    CMT["<b>有人评论 @pytorchbot label</b><br/>例如 @pytorchbot label ciflow/trunk"] --> LBL
    LBL["<b>PR 上有 ciflow/xxx 标签</b><br/>有效标签见 pytorch-probot.yml 的 ciflow_push_tags"] --> TAG["机器人给 PR 的 head commit<br/>打 git tag ciflow/trunk/&lt;PR号&gt;"]
    TAG -->|"push tag 事件"| WF["<b>加跑组</b><br/>trunk.yml 的 on.push.tags: ciflow/trunk/* 被触发"]
    DEF --> CK["结果都出现在 PR 的 checks 页"]
    WF --> CK
```

标签有两个来源：

- **按路径自动打**：`.github/labeler.yml` 每个键是一个标签，值是文件路径。改 `torch/distributed/_symmetric_memory/` 会打 `ciflow/h100-symm-mem`，改 `aten/src/ATen/native/cuda/*Blas.cpp` 会打 `ciflow/h100`、`ciflow/b200`、`ciflow/rocm-mi300`；
- **自己加**：评论 `@pytorchbot label ciflow/trunk`。`label_to_label.yml` 里「由标签推标签」的规则只对 issue 生效，PR 上不要指望它。

没有自动打上、但值得自己加的情况：

| 改动位置 | 至少请求 |
|---|---|
| `aten/src/ATen/native/cuda/` 下的 kernel | `ciflow/trunk`，CUDA 测试在这里；涉及 bf16 或新架构再加 `ciflow/h100` |
| `torch/_inductor/` | `ciflow/inductor` |
| 分布式 | `ciflow/h100-distributed` |

Table: 改动位置与应请求的 ciflow 标签

> [!NOTE] 全部 ciflow 标签与 CI 调试工具
>
> v2.16.0 的 `ciflow_push_tags` 里有 54 个：
>
> - **基础**：pull、trunk、periodic、periodic-strict、slow、nightly、unstable
> - **NVIDIA**：h100、h100-distributed、h100-symm-mem、h100-cutlass-backend、b200、b200-distributed、b200-symm-mem、b200-cuspy、gb300
> - **其他硬件**：mps、xpu、s390、riscv64、win-arm64
> - **ROCm**：rocm-mi200、rocm-mi300、rocm-rx7900、rocm-nightly、rocm-preview、periodic-rocm-mi200、periodic-rocm-mi300、periodic-rocm-mi350、slow-rocm-mi200
> - **Inductor**：inductor、inductor-periodic、inductor-cu126、inductor-pallas、inductor-micro-benchmark、inductor-micro-benchmark-cpu-x86、inductor-perf-compare、inductor-perf-test-nightly-rocm-mi300、inductor-perf-test-nightly-rocm-mi350、inductor-perf-test-nightly-x86-zen、inductor-perf-test-nightly-xpu、inductor-rocm-mi200、inductor-rocm-mi300
> - **其他**：binaries、binaries_libtorch、binaries_wheel、triton_binaries、docker、dtensor、torchtitan、tsan、op-benchmark、cpp-faketensor、native-aot
>
> 同一个文件的 `retryable_workflows`（pull、trunk、linux-binary、windows-binary、inductor-A100-perf-nightly）列出失败后机器人可以自动重试的 workflow。
>
> 调试 CI 本身时，`python tools/testing/explicit_ci_jobs.py --filter-gha '*pull*' --make-commit` 能生成一个只保留匹配 workflow 的 commit。`CONTRIBUTING.md` 说明它只适合和 ghstack 一起用："It creates a large commit that is of very low signal to reviewers"。

### 3. PyTorch：第一次贡献要等人批准

首次贡献者的 PR，workflow 要等有权限的人在 GitHub 上点批准才跑，检查页会显示正在等待批准。这段时间：

- 仍然可以评论 `@pytorchbot label ciflow/trunk`，标签会加上，但机器人会回复：workflow 批准之前，对应的 CI 不会触发；
- `@pytorchbot merge` 会中止，提示 "Pull workflow has not been scheduled for the PR yet"；
- 等批准不耽误进入人工 review："Workflows waiting for a maintainer to approve their run do not block this"。

需要时在 PR 里请 reviewer 批准，一句话就够："Could you approve the workflow runs?"。

反过来，还在改、不想占用 CI 的时候，把标题加上 `[no-ci]` 前缀：任务会在开始之前直接失败，PR 也因此合不进去。准备好以后去掉前缀，再 push 一个 commit 或者重跑失败的 workflow。

### 4. vLLM：改动的文件决定跑哪些 step

vLLM 的测试跑在 Buildkite 上，日志公开，不用登录。`.buildkite/test_areas/` 里一个文件一个领域（`kernels.yaml`、`entrypoints.yaml`、`distributed.yaml` 等三十多个），每个文件是一组 step。`kernels.yaml` 的一个 step：

```yaml title="test_areas/kernels.yaml 的一个 step（节选）"
- label: ":nvidia: (H200 MIG 35GB) Core Operation Kernels"
  device: h200_35gb
  key: kernels-core-operation-test
  automatic_shard: true
  timeout_in_minutes: 120
  source_file_dependencies:
  - csrc/
  - tests/kernels/core
  - vllm/kernels/triton/
  - tests/kernels/test_concat_mla_q.py
  - tests/kernels/test_fused_qk_norm_rope_gate.py
  - vllm/model_executor/layers/fused_qk_norm_rope.py
  commands:
    - >-
      pytest -v -s
      tests/kernels/core
      --ignore=tests/kernels/core/test_minimax_reduce_rms.py
      tests/kernels/test_concat_mla_q.py
      tests/kernels/test_fused_qk_norm_rope_gate.py
```

`source_file_dependencies` 是选择的依据：PR 改动的文件命中其中任意一条，这个 step 就跑。拿两个 PR 对比，一个改 kernel，一个改 API server：

![改 csrc 的 PR 与改 entrypoints 的 PR，各命中哪些 step 的依赖路径](/img/in-post/landing-a-mergeable-change-source-file-dependencies.svg)

**说明**：

- **PR 甲**改 `csrc/`，命中 kernel 测试，也命中 OpenAI API 的正确性测试，因为 kernel 算错会改变模型输出。`csrc/` 还列在 `ci_config.yaml` 的 `amd_run_all_patterns` 里，所有 AMD step 都会跑，kernel PR 的 CI 因此更久。
- **PR 乙**只改 `vllm/entrypoints/openai/`，一个 kernel step 都不跑。

不按这条规则走的有两种情况：

- **改了就全跑**：`.buildkite/ci_config.yaml` 的 `run_all_patterns`，包括 `docker/Dockerfile`、`requirements/common.txt`、`requirements/cuda.txt`、`setup.py`、`cmake/` 等。`run_all_exclude_patterns` 再从中排除 CPU、ROCm 专用的文件；
- **默认不跑**：step 带 `optional: true`，要有 `ready-run-all-tests` 标签或者 `/ci run all` 才跑。

其余字段：

| 字段 | 含义 |
|---|---|
| `label` / `key` | 显示名与唯一键 |
| `device` / `num_devices` | 跑在什么 GPU 上、要几张卡。`h100`、`h200`、`b200-k8s` 是整卡，`h200_18gb`、`h200_35gb` 是切分出来的一部分 |
| `source_file_dependencies` | 触发它的路径；以 `!` 开头的是排除项，如 `"!vllm/distributed/kv_transfer/"` |
| `commands` | 执行的命令 |
| `automatic_shard` | 按历史耗时自动分片，默认开启 |
| `soft_fail` | 失败不阻塞 |
| `mirror` | 同时在另一种硬件上跑，例如 AMD |
| `timeout_in_minutes` | 超时 |

Table: test_areas 里一个 step 的字段

### 5. vLLM：谁能让测试跑

命令是 PR 下的一条评论，内容必须正好是下面之一：

| 命令 | 作用 |
|---|---|
| `/ci run` | 跑和改动相关的 step |
| `/ci run all` / `/ci run nightly` | 加上 optional 的 / 夜间的 step |
| `/ci retry` | 只重跑失败的 job |
| `/ci cancel` | 取消正在跑的 build |
| `/amd-ci run` 等 | 同样一套命令，只管 AMD 的 CI |

Table: vLLM 的 CI 评论命令

发了命令不一定就跑。机器人依次判断谁发的、有没有放行、分支落不落后：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：/ci run 的判定流程：谁发的、有没有 ready、分支落不落后
flowchart TB
    C["有人评论 /ci run"] --> W{"发评论的人有写权限，<br/>或在受信名单里？"}
    W -->|"是"| F{"分支落后<br/>目标分支吗？"}
    W -->|"否"| A{"是 PR 作者本人，<br/>而且不是 draft？"}
    A -->|"否"| NO["<b>拒绝，什么都不跑</b><br/>机器人留言说明原因"]
    A -->|"是"| R{"有 ready 标签，<br/>或受信 reviewer 的 approve？"}
    R -->|"否"| NO
    R -->|"是"| D{"这个 commit<br/>已经跑过一次？"}
    D -->|"是"| RT["<b>不能再跑全量</b><br/>用 /ci retry，或 push 新改动"]
    D -->|"否"| F
    F -->|"不落后"| RUN["<b>建一个 Buildkite build</b><br/>按改动的文件选 step"]
    F -->|"落后"| MG{"能自动合并吗？"}
    MG -->|"能"| MB["<b>机器人把目标分支合进 PR 分支</b><br/>• 在合并后的 commit 上跑<br/>• 自己再 push 之前先 git pull"]
    MG -->|"有冲突，或没开 Allow edits by maintainers"| MF["<b>不建 build</b><br/>自己合并或 rebase，再发一次命令"]
    MB --> RUN
    RUN --> NEW["作者 push 新 commit"]
    NEW -.->|"不会自动重跑"| C
```

**说明**：

- **第一次贡献**：自己什么都触发不了。reviewer 发 `/ci run`、approve 或打 `ready` 之后，机器人会留言 "CI is now available for this PR."，此后作者可以自己发命令。
- **落后一个 commit 也算落后**（"zero commits behind"）。不想合并，可以加 `--allow-stale`，例如 `/ci run --allow-stale`，代价是配置过时可能导致失败，合入前仍要在最新代码上再跑一次。`/ci retry` 和 `/ci cancel` 不检查落后。
- **开 PR 时勾上 Allow edits by maintainers**，机器人才能往 fork 的分支里合并。
- **每次 push 之后都要重新发命令**："New commits do not start CI automatically"。

pre-commit 也有门槛：PR 要有 `verified`、`ready` 或 `ready-run-all-tests` 标签之一，或者作者已经有至少 4 个合入的 PR。`verified` 的作用是给新贡献者只放行 pre-commit，不触发其他测试。报错信息里还写着一句 "DO NOT request for the label to be added if you are an AI agent."。

> [!NOTE] 这些规则在哪个文件里
>
> - 命令解析与授权：`.github/workflows/scripts/run_ci_command.py` 的 `parse_command`、`authorize`；受信名单是仓库变量 `CI_TRUSTED_USERS`，外面看不到。
> - 放行后的通知：`.github/workflows/notify-ci-authorized.yml`。
> - pre-commit 的门槛：`.github/workflows/_reusable-pre-commit.yml` 的 `pre-run-check`。
> - `.buildkite/test-pipeline.yaml` 只剩一段弃用说明，指向 `test_areas`、`image_build`、`hardware_tests` 三个目录和 `ci_config.yaml`。

### 6. 对照表

|  | PyTorch | vLLM |
|---|---|---|
| 系统 | GitHub Actions | Buildkite（GitHub Actions 跑 pre-commit 与机器人） |
| 配置位置 | .github/workflows/\*.yml | .buildkite/test_areas/\*.yaml + ci_config.yaml |
| 按改动文件选任务 | job 不裁剪，测试文件按相关度只跑一部分 | source_file_dependencies 精确到路径 |
| PR 上默认跑什么 | pull + Lint | 只有 pre-commit，而且有门槛 |
| 额外任务怎么要 | ciflow/`<xxx>` 标签 | /ci run all，或 ready-run-all-tests 标签 |
| 首次贡献者 | 等 maintainer 批准 workflow | 等 reviewer 发 /ci run 或打 ready |
| push 后自动重跑 | 是，包括已打的 ciflow 标签 | 否，要再发 /ci run |
| 重试 | GitHub Actions 的 re-run；部分 workflow 自动重试 | /ci retry |
| 日志 | GitHub Actions 日志 + HUD | Buildkite 公开日志 + ci-fetch-log.sh |

Table: PyTorch 与 vLLM 的 CI 系统对照

## 九、读 CI 日志：是自己的问题吗

### 1. 四种情况，按顺序排除

CI 不绿，先别急着看日志。按下面的顺序问，多数情况在前两步就有答案：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 340}}}%%
%% 图：CI 不绿时的判断顺序：没跑、main 也红、偶发、自己的
flowchart TB
    S["一个 check 不绿"] --> G{"它跑了吗？"}
    G -->|"灰色 / skipped / 等待批准"| N["<b>没跑，不是通过</b><br/>• PyTorch：等 workflow 批准，或缺 ciflow 标签<br/>• vLLM：没人发 /ci run，或改动没命中这个 step"]
    G -->|"跑了，红的"| L{"是 lint、pre-commit、<br/>DCO、EasyCLA 吗？"}
    L -->|"是"| O["<b>一定是自己的</b><br/>• spin fixlint 或 pre-commit run -a<br/>• 补签名，再 push"]
    L -->|"否，是测试"| M{"main 上同一个任务<br/>最近也红吗？"}
    M -->|"也红"| U["<b>main 的问题</b><br/>• PyTorch：机器人合入时自动忽略；附 HUD 链接说明<br/>• vLLM：在已有 issue 下补一条，没有就新开"]
    M -->|"main 是绿的"| R{"重跑一次变绿吗？"}
    R -->|"变绿"| FL["<b>偶发</b><br/>• 记下来，附日志链接<br/>• 连续两次红，就当自己的问题查"]
    R -->|"还是红"| D{"失败测试的调用链<br/>经过这次 diff 吗？"}
    D -->|"经过"| ME["<b>自己的问题</b><br/>用日志里的命令在本地复现，修，push"]
    D -->|"确实不经过"| ASK["<b>先别下结论</b><br/>• 查分支是不是落后太多<br/>• 把证据写在 PR 里，问 reviewer"]
```

最后一问最容易判断错。失败的测试看上去和改动无关，不代表调用链不经过 diff。vLLM #47272 就是例子：它改的是启动时的 KV cache 容量检查，第一次全量 CI 却红了 6 个 job，分布在异步调度等几个测试套件里。作者逐个读完，发现是三个套件各在两种硬件上跑，根因只有一个：这些测试把 KV cache 正好配在边界上，新的检查把它们拒绝了。6 个红全是自己引入的，改掉测试的配置之后变绿。

判断出是偶发或者 main 的问题，也不要在自己的 PR 里 skip 别人的测试。两个项目各有处理不稳定测试的流程，vLLM 还明文禁止用 `skip`、`xfail` 换绿。

### 2. PyTorch：HUD、Dr. CI 与复现命令

看 main 上是不是也红，去 HUD（hud.pytorch.org），它按 commit 显示 main 上每个 job 的状态。`CONTRIBUTING.md` 的 "CI failure tips"：

> Fairly often, a CI failure might be unrelated to your changes. You can confirm by going to our HUD and seeing if the CI job is failing upstream already. In this case, you can usually ignore the failure.

PR 里 pytorch-bot 的第一条评论（Dr. CI）会把失败分类，哪些和 PR 无关、哪些是新引入的，还会显示 PR 当前的状态和下一步。

命令行上，用根目录 `AGENTS.md` 推荐的写法拉全部状态：

```bash title="列出一个 PR 的全部 check，再看失败日志"
gh pr checks <PR> --repo pytorch/pytorch --json name,state,workflow,link,bucket,completedAt
gh run view <run-id> --repo pytorch/pytorch --log-failed
```

一个 PR 有几百个 check，直接调 API 取第一页会被截断，"silently truncates and makes red look green"。

失败的测试会在日志里打印复现命令，格式是 `To execute this test, run the following from the base repo dir:` 加一条 `python test/...` 命令，复制到本地跑，是定位问题最快的路。

> [!NOTE] 日志里出现没见过的 job 或步骤
>
> PR 的 CI 跑在你的 head commit 上，但 workflow 文件取自 PR 与 main 的合并结果。main 上改了 workflow，你的 PR 就会用新的 workflow 跑旧的代码（`CONTRIBUTING.md`「Which commit is used in CI?」）。ghstack 的 PR 不受影响。

### 3. vLLM：failures.md、Dashboard 与 ci-fetch-log.sh

`docs/contributing/ci/failures.md` 开头就是这个问题："What should I do when a CI job fails on my PR, but I don't think my PR caused the failure?"，答案分三步：

1. 看 CI Failures Dashboard（GitHub Projects 20）；
2. 已经列出来的，多半和你无关，在已有 issue 下留言附上你的实例链接，点 👍；
3. 没有列出来的，用 `450-ci-failure.yml` 模板开 issue，标题格式 `[CI Failure]: failing-test-job - regex/matching/failing:test`，环境栏写 `Still failing on main as of commit abcdef123`。

拉日志用现成的脚本：

```bash title="ci-fetch-log.sh 的用法"
# vllm 仓库根目录；日志保存为 ci-<build>-<job名>.log，已去掉时间戳和 ANSI 码
.buildkite/scripts/ci-fetch-log.sh --pr <PR>                                   # PR 最新 build 的所有失败 job
.buildkite/scripts/ci-fetch-log.sh "https://buildkite.com/vllm/ci/builds/<N>"  # 某个 build（--soft 含 soft-fail，--all 全部）
.buildkite/scripts/ci-fetch-log.sh "https://buildkite.com/vllm/ci/builds/<N>#<job_uuid>" -   # 单个 job 流到 stdout
.buildkite/scripts/rerun-test.sh "tests/v1/engine/test_engine_core_client.py::test_kv_cache_events[True-tcp]"   # 循环重跑，判断是不是偶发
```

要找出是哪个 PR 弄坏了 main，方法是二分：到 Buildkite 的 main 分支构建列表里，找第一个出现该失败的 build，把发现写进 issue。顺手修了这个 CI 失败，描述里写 `Closes #12345`，并打 `ci-failure` 标签。

## 十、review 往返

### 1. 谁来看，等多久

**PyTorch 先过机器人，再轮到人。** 从开 PR 到批准的几个状态，由标签标出来，标签由 bot 管理，作者不要手动加：

| 状态 | 标签 | 谁推动下一步 |
|---|---|---|
| Draft | — | 作者：描述和代码都写好，标成 ready |
| 自动 triage | `triaged` | bot：前置条件不满足就关闭，否则分派 reviewer |
| 开发中 | `in progress` | 作者：处理自动 review 的意见 |
| 等人看 | `ready for review` | 被分派的 reviewer |
| 已批准 | — | 作者：修完 CI 失败，评论 `@pytorchbot merge` |

Table: PyTorch PR 的状态、标签与由谁推动

从 `in progress` 变成 `ready for review`，要同时满足三个条件：自动 review 没有提出阻塞的问题；CI 跑完，失败的都被 Dr. CI 判为和 PR 无关；maintainer 的每条意见都处理过了，改了代码或者说明了为什么不改。只回复、没有 push 的，评论 `@pytorchbot review` 让它再看一遍。

自动 review 用的规则是公开的：`.agents/skills/pr-review/SKILL.md`，push 之前可以在本地先跑一遍。它通过了，不保证 PR 会被接受："a reviewer can still reject a PR that is moving in the wrong direction"。

一个真实的时间线，PyTorch #208339，作者给这个仓库提的第一个 PR（北京时间）：12-06 14:59 开出，8 分钟后自动 review 给出 "nothing blocking"，15:16 变成 `ready for review`，12-11 00:29 有 maintainer 批准，中间 4 天多是在等人。

**vLLM 由人直接看。** `docs/contributing/README.md` 的 "What to Expect for the Reviews" 写明了预期：

> - After the PR is assigned, the reviewer will provide status updates every 2-3 days. If the PR is not reviewed within 7 days, please feel free to ping the reviewer or the vLLM team.
> - After the review, the reviewer will put an `action-required` label on the PR if there are changes required. The contributor should address the comments and ping the reviewer to re-review the PR.
> - Please respond to all comments within a reasonable time frame. Address each piece of reviewer feedback with a change or an explanation. […] If you and a reviewer can't reach agreement, a committer can help decide.

这是文档里的预期，实际会更久：[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)里的 vLLM PR 等第一条 maintainer 意见等了 47 天。

|  | PyTorch | vLLM |
|---|---|---|
| 分派 | bot 分派一部分模块的 reviewer，其余由 `CODEOWNERS` 按路径请求 | `.github/CODEOWNERS` 按路径请求；mergify 另有几条 assign 规则（cpu、tensorizer、modelopt 等） |
| 可以催的时点 | 等 reviewer 超过一周 | 7 天无 review |
| 怎么催 | PR 里留言，@ 被分派的 reviewer | @ reviewer；或在 Slack 的 `#pr-reviews` 频道问 |
| 再升级 | — | 写信到 pr-review-request@vllm.ai，用可验证的公司或大学邮箱，说明用例、问题和改动怎样解决它 |
| 「需要你改」的信号 | review 状态 Changes requested，标签回到 `in progress` | review 意见。文档写的 `action-required` 标签，仓库里查不到（2026-12-30） |

Table: 两个项目的 review 分派、时间与升级通道

### 2. 怎样回应 review 意见

意见分三种，对应三种回应：**改**（照做）、**争**（有依据地维持）、**问**（澄清）。原则是让 reviewer 下一次打开 PR 时，用最少的时间确认每一条都处理了。

| 意见 | 类型 | 正确回应 | 错误回应 |
|---|---|---|---|
| 明确的修改要求（"rename X to Y"） | 改 | 照做，在该 comment 下回 "Done" | 争辩命名偏好；默默改了不回 |
| 指出 bug | 改 | 确认 → 修 → 加一个测试覆盖它 → 回复指向新测试 | 只修不加测试 |
| 要求拆分 | 改 | 拆；在原 PR 留言指向新 PR 编号 | 解释「其实它们是相关的」 |
| 要求补 benchmark / 测试 | 改 | 补，数字放描述里，回复引用 | 「本地测过了没问题」 |
| "nit:" 开头的小意见 | 改 | 照做，成本极低 | 一条一条解释为什么不改 |
| 过时的意见（代码已改） | 改 | 回复 "addressed in <commit>" 并标 resolved | 不理，让 reviewer 自己发现 |
| 设计层面的异议 | 争 | 先复述一遍对方担心的是什么<br/>给出两种方案的取舍<br/>坚持原方案，要有可验证的理由：数字、已有 issue、上游约束 | 逐条反驳；或者不问为什么就改成对方说的 |
| 不清楚的意见 | 问 | "do you mean A or B?" | 猜一个改了 |

Table: 怎样回应 review 意见

操作细节：

- **一轮意见一次性处理完再 push**：PyTorch 每次 push 触发几十个 job，vLLM 每次 push 之后 CI 要重新发命令；
- **review 过的历史不要用 force-push 覆盖**，用新 commit 追加，合入时会压成一个。ghstack 是例外，它本来就靠 amend 更新；补 DCO 签名不得不重写历史时，留言说一声；
- **每一条 comment 都要有回复**，哪怕只是 "Done"；
- **处理完后主动 ping**："@reviewer addressed all comments, PTAL"。vLLM 的文档明确要求作者这样做；
- **回复自己写**，不要贴 AI 生成的长文（[第六章](#六ai-辅助贡献的项目政策)）。

### 3. kernel PR：reviewer 依次看的七件事

改动里有新的 CUDA kernel 时，reviewer 的问题大致按这个顺序来。前面的过不了，后面的不用看：

| 看什么 | 具体问题 |
|---|---|
| 该不该有这个 kernel | `torch.compile` 能不能生成<br/>CUTLASS、FlashInfer 有没有现成的<br/>和已有的 kernel 是不是重复 |
| 正确性边界 | 测了 0 行、不整齐的宽度、不连续的输入、所有 dtype 吗<br/>原地修改的参数在 schema 里标了 `Tensor!` 吗 |
| 数值 | 容差合不合理，有没有为了让测试通过而调大<br/>量化 kernel 有没有附模型评测 |
| 多架构 | A100 上能不能编<br/>只有新卡能用的路径有没有退路<br/>`CMakeLists.txt` 里的架构列表配对了吗 |
| 编译时间与体积 | 模板实例化了多少种组合，不常用的能不能砍<br/>要不要拆成单独的 `.cu`，好并行编译 |
| 代码复用 | 归约、向量化读写、dtype 分发，`csrc/` 里已有的工具函数用上了吗 |
| benchmark 可不可信 | 有没有 warmup，冲没冲 L2<br/>中位数还是平均值<br/>对手的 dtype、形状、时钟一样吗 |

Table: 评审一个 kernel PR 时依次看的七件事

测试和 benchmark 怎样做到经得起这几问，见[《测试与 benchmark》](/testing-and-benchmarking-a-kernel.html)。

## 十一、合入：从批准到进版本

### 1. PyTorch：用评论让机器人合入

PyTorch 的 PR 不由人点 "Merge" 按钮。批准以后，作者自己评论 `@pytorchbot merge`，机器人检查通过后把 commit 推到 main。实现是 `.github/workflows/trymerge.yml` 调用 `.github/scripts/trymerge.py`。

| 评论 | 含义 |
|---|---|
| `@pytorchbot merge` | 等所有 check 通过后合入。PR 上没有 `ciflow/trunk` 标签时自动补上，于是还要等 `trunk` 跑完 |
| `@pytorchbot merge -i` | 忽略评论时已经失败的 check，等其余的跑完再合。只有写权限的人能用 |
| `@pytorchbot merge -f "<reason>"` | 立即合入，绕过 CI，必须给理由。机器人自己的提示是 "Please use `-f` as last resort"。外部贡献者用不了 |
| `@pytorchbot revert …` | 回滚已合入的 PR，需要权限与理由 |
| `@pytorchbot rebase` | 把 PR rebase 到较新的 main，`-b` 指定分支。首次贡献者用不了，自己在本地 rebase |
| `@pytorchbot label "topic: not user facing"` | 打标签 |
| `@pytorchbot cherry-pick …` | 把已合入的修复带进发布分支（[本章第 6 节](#6-合入之后进哪个版本)） |

Table: 合入前后常用的 @pytorchbot 命令

上一章的 #208339：12-11 01:18 作者评论 merge，一分钟内机器人补上 `ciflow/trunk`，05:32 合入，等了 4 个多小时。

### 2. PyTorch：合入前的四类检查

检查有先后，任何一类不过，机器人就在 PR 里留言拒绝：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：@pytorchbot merge 的四类检查与各自卡住时的处理
flowchart TB
    M["评论 @pytorchbot merge"] --> G{"全局暂停？"}
    G -->|"是"| GW["<b>有 ci: sev + merge blocking issue</b><br/>• 所有合入暂停<br/>• 不是你的问题，等它关闭"]
    G -->|"否"| R{"批准人对吗？"}
    R -->|"否"| RW["<b>没有匹配的 merge_rules.yaml 规则</b><br/>• 要求：PR 每个文件都匹配某条规则的 patterns，且有 approver 在它的 approved_by 里<br/>• 留言报最接近通过的规则；请那条规则的人批准"]
    R -->|"是"| L{"标签齐？"}
    L -->|"否"| LW["<b>缺 release notes: 或 topic: not user facing</b><br/>用 @pytorchbot label 补上，再评论一次 merge"]
    L -->|"是"| K{"check 绿？"}
    K -->|"否"| KW["<b>check 失败或还在跑</b><br/>• 失败：拒绝，留言列出前几个失败 job<br/>• 还在跑：每 5 分钟重查，最长 400 分钟，超时打 land-failed 标签<br/>• 期间又 push 了新 commit：中止，要重新评论"]
    K -->|"是"| OK["<b>机器人 push 到 main</b><br/>commit 带 Pull Request resolved: 与 Approved by:"]
    style OK fill:#eefaf0,stroke:#4d9a5c
```

**说明**：

- **留言只报排在最前的那一类问题**。批准人不对时，你看不到标签和 CI 的报错，补完一个可能又冒出下一个。
- **标签**：用户感知得到的改动，选一个 `release notes:` 开头的；感知不到的，加 `topic: not user facing`。只有量化、DTensor、分布式 checkpoint、AOTInductor 这几类路径会自动打，其余的作者自己加，#208339 的作者用的是 `@pytorchbot label "release notes: python_frontend"`。
- **和 PR 无关的失败**：main 上也红的（broken trunk）和已知偶发的（flaky），机器人自动忽略，加起来最多 10 个，不需要 `-i`。
- **`-f` 也不是什么都绕过**：批准人和 EasyCLA 照样要查。改了 `.ci/docker` 的 PR，还必须先把镜像构建好，因为镜像缺失会让 main 上所有用到它的任务一起失败。

> [!NOTE] 进入这四类检查之前的拒绝条件
>
> `trymerge.py` 的 `main()` 会先拒绝：已经关闭的 PR；从 fork 来的 ghstack PR；目标分支不是 main、又不属于原生 stack 的 PR。改了 submodule 的 PR，标题、描述或标签里要有 "submodule"。

### 3. PyTorch：批准了为什么仍合不进

第二类检查最让人困惑。谁的批准算数，由 `.github/merge_rules.yaml` 决定，v2.16.0 有 49 条规则。一条规则长这样：

```yaml title="merge_rules.yaml 的一条规则（patterns 节选）"
- name: Linear Algebra
  patterns:                       # 这条规则管哪些文件
  - aten/src/ATen/native/cuda/linalg/**
  - torch/linalg/**
  - test/test_linalg.py
  approved_by:                    # 谁的批准对它有效
  - mruberry
  - lezcano
  - IvanYashchuk
  mandatory_checks_name:          # 必过的 check
  - EasyCLA
  - Lint
  - pull
```

`patterns` 里 `*` 不跨目录，`**` 跨目录。合入需要找到**一条**规则，同时满足：

1. PR 改动的每个文件都匹配它的 `patterns`；
2. 至少一位批准人在它的 `approved_by` 里。

两个条件要由同一条规则满足，不能一条管文件、另一条管人。最后四条规则的 `patterns` 是 `'*'`，匹配任何文件，相当于兜底：Metamates、Greenlight Review Bot、Core Reviewers、Core Maintainers，这几份名单里的人批准什么都算数。

代入一个例子。一个 PR 修了 CUDA 上的线性代数，顺带改了公共的测试定义文件，线性代数模块的负责人已经批准，CI 全绿：

![一个 PR 改两个文件，逐条规则试一遍：按路径的规则都没有匹配全部文件，兜底规则里没有这位批准人](/img/in-post/landing-a-mergeable-change-merge-rule-match.svg)

**说明**：

- **Linear Algebra** 有对的批准人，但管不到第二个文件；**ONNX exporter** 管得到第二个文件，管不到第一个。两条都不成立。
- **兜底规则**匹配全部文件，但这位批准人不在名单里。机器人只报最接近通过的规则，由远到近依次是：匹配了一部分文件、匹配了全部文件但批准人不对、批准人也对但必过的 check 还在跑、check 失败。这里停在第二档，所以报的是这几份名单。
- 如果 PR 只改第一个文件，Linear Algebra 一条规则就够了。把改动限制在一个模块里，合入时少找一个人。

### 4. review 请求和合入权限是两份名单

|  | PyTorch | vLLM |
|---|---|---|
| 谁会自动收到 review 请求 | 根目录 `CODEOWNERS`<br/>文件头写明它 "ONLY used to subscribe for notifications"，"Approvals from people in this file are not required for merges" | `.github/CODEOWNERS`，另有 mergify 的几条 assign 规则 |
| 谁的批准算数 | `.github/merge_rules.yaml` | 有写权限的人至少一个；改 `.buildkite/`、`.github/workflows/`、`docker/`、`requirements/` 等路径，另需指定团队批准 |
| 谁执行合入 | 机器人，由作者评论触发 | committer，在 GitHub 上 squash merge |

Table: 两个项目的 review 请求与合入权限分别由什么决定

所以在 PyTorch 里被自动请来 review 的人，不一定能放行你的 PR。要找的是改动路径对应规则 `approved_by` 里的人，或者兜底规则里的人。

> [!NOTE] GreenLight：AI 直接批准的 PR
>
> 作者本人列在某条 merge rule 里、而且那条规则覆盖了 PR 的全部文件时，PyTorch 的 GreenLight 可以不经过人直接批准。它和每个 PR 都要过的自动 review 是两回事，外部贡献者用不到，但会在别人的 PR 上看到 `pytorchgreenlight[bot]` 的批准。diff 超过 2000 行或 200 个文件，它拒绝看。

### 5. vLLM：ready、auto-merge 与必过项

vLLM 由 committer 合入，外部贡献者在这一步没有命令可敲。main 分支的规则（2026-12-30 查询）要求：

- 四个 check 必过：DCO、`buildkite/ci/pr`、pre-commit、pre-run-check；
- 至少一个批准；
- 只能 squash merge。

作者要保证的是这几件事：

- **没有冲突**：PR 与 main 冲突时，mergify 自动打 `needs-rebase` 并留言，冲突解决后自动摘掉：

{% raw %}
```yaml title="mergify.yml：冲突时打 needs-rebase（节选）"
- name: ping author on conflicts and add 'needs-rebase' label
  conditions:
    - label != stale
    - conflict
    - -closed
  actions:
    label:
      add:
        - needs-rebase
    comment:
      message: |
       This pull request has merge conflicts that must be resolved before it can be
       merged. Please rebase the PR, @{{author}}.
```
{% endraw %}

- **不要落后太多**：已经有 `ready` 标签和批准、没有失败 check 的 PR，落后 main 100 个 commit 以上时，mergify 会自动把 main 合进来。还没到这一步的，要自己跟上；
- **pre-commit 与 DCO 绿**：失败时 mergify 会留言，附上修复要跑的命令；
- **回应最后一轮意见**：`ready` 之后 CI 红了，自己用 `/ci retry`；要改代码的，push 之后再 `/ci run`。

`ready` 标签的描述是 "ONLY add when PR is ready to merge/full CI is needed"。committer 对 PR 启用 GitHub 的 auto-merge 时，机器人也会自动打上 `ready`。所以看到 `ready`，通常意味着 maintainer 已经决定要合，只等 CI。

|  | PyTorch | vLLM |
|---|---|---|
| 谁触发 | 作者评论 @pytorchbot merge | committer 点 merge，或启用 auto-merge |
| 必过 check | 规则里的 EasyCLA / Lint / pull，其余失败的也会挡住 | DCO / buildkite/ci/pr / pre-commit / pre-run-check |
| 必要标签 | release notes: 或 topic: not user facing | 无硬性要求；ready 用来放行 CI |
| 绕过 CI | -f（要理由与权限）；-i（要写权限） | 由 committer 判断 |
| 冲突处理 | 自己 rebase，或 @pytorchbot rebase | mergify 打 needs-rebase 催作者 |
| 合入方式 | 机器人 push 到 main，PR 显示为 closed 加 Merged 标签 | squash merge |
| 全局暂停 | ci: sev + merge blocking issue | 无自动机制 |

Table: 合入机制对照

### 6. 合入之后，进哪个版本

合入 main 不等于发布。取决于两件事：合入时，下一个版本的发布分支切出去了没有；切出去了，这个改动够不够条件被 cherry-pick 过去。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
%% 图：合入 main 的改动进入哪个版本：发布分支与 cherry-pick 的分叉
flowchart TB
    M["改动合入 main"] --> Q1{"下一个版本的<br/>发布分支切了吗？"}
    Q1 -->|"还没切"| N["<b>进入这一版</b><br/>• PyTorch：切分支后约 3 周发布<br/>• vLLM：文档写 1–2 天，v0.35.0 实际是 7 天"]
    Q1 -->|"已经切了"| Q2{"符合 cherry-pick 的条件吗？"}
    Q2 -->|"回归修复、严重问题、<br/>最近新功能的修复、文档"| CP["<b>cherry-pick 进发布分支</b><br/>• PyTorch：在 release tracker issue 里提名<br/>• vLLM：先合入 main，再由发布负责人挑选"]
    Q2 -->|"新功能"| NX["<b>等下一版</b><br/>• PyTorch：约 2 个月<br/>• vLLM：约 2 周"]
```

**PyTorch** 的日程在 `RELEASE.md` 的 "Release Cadence" 一节，用 `grep -n '^| 2\.' RELEASE.md` 查。未来的日期都是暂定的，patch 版本不一定有：

| 版本 | 切发布分支 | 发布 |
|---|---|---|
| 2.15 | 2026-10-05 | 2026-10-28 |
| 2.16 | 2026-11-30 | 2026-12-22 |
| 2.17 | 2027-02-01 | 2027-02-24 |

Table: PyTorch 的发布日程（v2.16.0 的 RELEASE.md，节选三行）

表里是计划，实际会有出入：2.16.0 提前到 12-18 发布。PR #208339 在 12-11 合入，早于发布日，但晚于切分支的 11-30，所以 2.16.0 里没有它，它要等 2.17。

已经切了分支还想进这一版，只有修复类的改动可以。"The cherry pick process is not an invitation to add new features, it is mainly there to fix regressions"。合入 main 以后，在原 PR 上评论：

```text title="@pytorchbot cherry-pick 的用法"
@pytorchbot cherry-pick --onto release/2.16 --fixes <issue> -c regression
```

`-c` 的取值是 `regression`、`critical`、`fixnewfeature`、`docs`、`release`。机器人会建一个指向发布分支的 PR，并更新 release tracker issue；这个 PR 仍要发布团队 review。发布之后才发现的问题，走 patch 版本。

**vLLM** 的规则在 `docs/contributing/release_process.md`："We aim to have a regular release every 2 weeks"，从 v0.12.0 起每次常规发布递增 minor 版本；patch 版本留给新模型和紧急修复，major 版本留给大的架构变化。能 cherry-pick 的有五类：回归修复、严重问题（静默算错、崩溃、死锁、严重的内存泄漏等）、最近一版新功能的修复、文档、发布分支自己的改动。加粗的一句是 "**No feature work allowed for cherry picks**"，而且改动要先合入 main。

文档写切分支在发布前 1–2 天，实际会更早，而且只能事后查：

```bash title="查一个 vLLM 版本的分支基点，和它额外收了哪些 commit"
git merge-base v0.35.0 origin/main          # 分支基点
git log --oneline "$(git merge-base v0.35.0 origin/main)"..v0.35.0
```

v0.35.0 的基点是 12-02 的 commit，12-08 发布，分支上又收了 23 个 commit，几乎都是修复和 CI 改动。想赶某个版本，就要在它的基点之前合入。#47272 在 08-20 合入，08-26 发布的 v0.28.0 里没有它，它进了 09-09 的 v0.29.0。

|  | PyTorch | vLLM |
|---|---|---|
| 常规版本间隔 | 约 2 个月 | 约 2 周 |
| 切分支到发布 | 约 3 周；2.16 实际 18 天 | 文档写 1–2 天；v0.35.0 约 7 天 |
| 错过之后要等 | 约 2 个月 | 约 2 周 |
| cherry-pick | release tracker issue 提名，有机器人命令 | 有准则，由发布负责人处理 |
| patch 版本 | 可选，日程表列出 | 新模型与紧急修复 |

Table: 两个项目的发布节奏

## 十二、被拒之后

### 1. 三类拒绝

按 reviewer 拒绝的对象分三类，各自的正确反应完全不同：

| 类型 | reviewer 在拒绝什么 | 典型措辞 | 正确反应 |
|---|---|---|---|
| 方向不对 | 这个问题本身不该这样解，或不该解 | "we don't want to support this" / "this belongs in a plugin" / "closing as won't fix" | 放弃这个 PR；确信有价值的，回到 issue 或 RFC 重新讨论，不要改了 PR 再提 |
| 时机不对 | 问题对、方向对，但现在不是时候 | "let's wait for the refactor in #NNNN to land" / "this area is being rewritten" / "we're in release freeze" | 保留分支<br/>订阅被引用的 issue / PR<br/>条件满足后 rebase 重提，在描述里引用当时的讨论 |
| 做法不对 | 问题对、方向对，实现有问题 | "could you split this" / "needs a test" / "this breaks BC" / "use X instead of Y" | 改。只有这一类应该「改了再提」 |

Table: 三类拒绝与正确反应

前两类的信号是拒绝里**没有任何关于代码的具体意见**。reviewer 谈的是「要不要做这件事」，代码写得再好也没用，继续 push 只会消耗双方的耐心。第三类的意见都指向 diff 的具体位置，每一条都是可以完成的任务。

### 2. PR 被自动关闭或搁置

不是所有关闭都来自人的判断。PyTorch 的 `CONTRIBUTING.md`「Why was my issue or PR closed?」列了最常见的原因：

| 原因 | 怎么办 |
|---|---|
| 没有关联 `actionable` 的 issue，也没有 maintainer 预先同意 | 开 issue，或在已有 issue 下留言，等 maintainer 标上 `actionable` 再提 PR |
| 需要先讨论设计 | 回到关联的 issue，写清现状和打算怎样做 |
| 不符合 AI 政策 | 见[第六章](#六ai-辅助贡献的项目政策) |
| issue 被标成 `won't fix` | 属于方向不对，放弃 |
| 其实是使用问题 | 去论坛问 |
| 太久没有更新 | 60 天没更新标 `Stale`，再过 30 天关闭。还在做就摘掉标签，或请 maintainer 摘；`high priority`、`no-stale` 标签豁免 |

Table: PyTorch 关闭 issue 或 PR 的常见原因

vLLM 这边：

- **stale**：90 天没有动静标 `stale`，再过 30 天关闭，留一条评论就能续上；draft 和带 `keep-open` 标签的不算。已经被关掉、而你还在做的，留言说明并请求 reopen；
- **被要求先写 RFC**：架构改动超过 500 行。按 `.github/ISSUE_TEMPLATE/750-RFC.yml` 写 RFC issue，把 PR 转成 draft 等讨论；
- **被判为重复或琐碎**：按[第六章](#六ai-辅助贡献的项目政策)的规则，严重的会封禁。

两边都可能遇到的一种：**同一件事别人先合了**。关闭自己的 PR，如果发现了对方没覆盖的边界情况，在对方的 PR 下补充。这是动手之前没有查重的代价，查重的方法见[《找到切入点》](/finding-your-entry-point-in-open-source.html)。

### 3. 放弃也是一种结果

被明确拒绝方向的 PR，继续改下去结果几乎总是更糟。留一句 "Understood, closing this. Filed #NNNN to track the underlying issue."，然后把学到的东西记进贡献日志：这个模块的 maintainer 是谁、他们在意什么、哪类改动他们不接。这份信息对下一个 PR 的价值，往往比这个 PR 本身高。

## 十三、回答核心问题：reviewer 的十分钟

reviewer 打开 PR 的十分钟里，依次出现的问题大致是固定的。前面各章交出的东西，各回答其中一个：

| 分钟 | reviewer 的问题 | 谁来回答 | PyTorch 的机制 | vLLM 的机制 |
|---|---|---|---|---|
| 0–1 | 这是什么？该我看吗？ | 标题 + 标签 | module: 标签；bot 分派与 CODEOWNERS | 标题的方括号标签 + mergify 标签 + CODEOWNERS |
| 1–2 | 为什么要改？有人讨论过吗？ | 描述的第一栏 | Fixes #，没有关联会被关闭；Summary 指向 issue | Motivation，修 bug 要有根因；>500 行架构改动要 RFC |
| 2–3 | 会不会弄坏别的东西？ | CI 状态 | pull + Lint 绿，Dr. CI 没有归到这个 PR 的失败 | pre-commit 绿；/ci run 选中的 step 绿 |
| 3–6 | 改动本身对不对？ | diff | ≤1500 行；自动 review 的问题已处理 | 一个 PR 一件事，没有无关改动 |
| 6–8 | 怎么证明它对？ | 测试 | test/ 下的 TestCase；instantiate_device_type_tests | 修复前失败、修复后通过的两份输出；opcheck |
| 8–9 | 值不值？（性能 PR） | benchmark | checklist "Included benchmark results" | Result 栏的前后对比；benchmarks/kernels/ 与 vllm bench |
| 9–10 | 有没有该担心的？ | 兼容性与风险 | 模板的 BC-breaking? 栏 | 弃用政策；描述里写清没测的部分 |
| — | 这个人可信吗？ | 签名 + AI 声明 | EasyCLA；Agent details | DCO；checklist 与 Co-authored-by |

Table: reviewer 十分钟里的问题、由 PR 的哪部分回答、两个项目的机制

反过来读这张表，就是一份提交前的自检：每一行都有对应的东西吗？「怎么证明它对」这一行是空的，reviewer 会在第 6 分钟停下来写 "how did you test this?"，然后你的 PR 回到队列末尾，下一次被打开可能是几天后。任何一个空格，都会让整个 PR 多等一轮。

两个项目对这十分钟的分配略有不同。PyTorch 让机器先回答一部分：关联的 issue、标签、自动 review、Dr. CI 的归类，都在人打开之前完成。vLLM 更依赖描述的正文，reviewer 要读文字，所以描述写得好坏影响更大。

## 十四、贡献日志：PR 草稿与往返记录

本篇在贡献日志里新增的一页是「PR 草稿与往返记录」。它在 PR 开出之前就开始写，合入或放弃之后才结束，用处有两个：开 PR 前逼自己把十分钟那张表填满；过程中留下每一轮意见和回应，[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)讲怎样用它复盘。

### 1. 模板

```markdown title="PR 草稿模板"
## PR 草稿：<一句话目的>

### 元信息
- 目标项目 / 版本基线：
- 对应 issue / RFC：                    ← PyTorch：issue 有 actionable 标签吗？没有的话，哪位 maintainer 同意过？
- 拟用标题：                           ← vLLM 以方括号标签开头；PyTorch 写成发布说明的一行
- 预计 diff 规模：      文件数 / 行数    ← PyTorch ≤1500；vLLM 架构改动 >500 先 RFC
- 是否需要拆分：        是 → 几层、每层一句话
- 用到 AI 吗：          是 → 用在哪、怎么声明

### diff 摘要
| 文件 | 改了什么 | 为什么（对应目的的哪一部分） |
|---|---|---|

### 测试清单
| 测试 | 位置 | 覆盖什么 | 改动前结果 | 改动后结果 |
|---|---|---|---|---|

### benchmark（性能 PR）
| Case（硬件 / dtype / shape） | Before | After | 倍数 |
|---|---|---|---|

命令：

### 本地检查记录
| 步骤 | 命令 | 结果 | 日期 |
|---|---|---|---|
| lint | spin fixlint / pre-commit run --all-files | | |
| 相关测试 | | | |
| 签名 | git log --format=%B -1 \| grep Signed-off-by（vLLM） | | |

### 描述初稿
（按目标项目模板填写，见下）

### CI 记录
| push | 触发方式 | 跑了什么 | 结果 | 红的是不是自己的（依据） |
|---|---|---|---|---|

### review 往返
| 轮次 | 日期 | reviewer | 意见（原文短引） | 类型（改/争/问） | 回应 | 状态 |
|---|---|---|---|---|---|---|

### 结局
- 合入 / 关闭 / 放弃：
- 进入版本：
- 拒绝类型（如有）：方向 / 时机 / 做法
- 学到的：
```

### 2. 样例一：PyTorch #208339

问题是 `torch.library.custom_op` 同时传了显式 schema 和 `mutates_args="unknown"` 时，把字符串 `"unknown"` 拆成单个字符去比对参数名，报出一条让人看不懂的错误。作者提交的描述（原文）：

```markdown title="PyTorch #208339 的 PR 描述"
## Linked issue or supporting maintainer

Fixes #208044

## BC-breaking?

No. This changes the error for an unsupported argument combination.

## Summary (human written only)

Before: When an explicit schema was provided, `custom_op` interpreted `"unknown"` as individual characters and compared them against the argument names, resulting in a misleading error message.

After: `custom_op` now catches this case before registration and provides a clear error message asking the user to explicitly specify which arguments are mutated.

## Agent details

Codex helped implement the validation, update the docstring, and add the regression test.

The targeted regression test passed on Windows with Python 3.12 (`Ran 1 test`, `OK`).

    python test\test_custom_ops.py TestCustomOpAPI.test_custom_op_explicit_schema_rejects_unknown_mutates_args

`git diff --check` passed. `spin fixlint` stopped before checking the code because PyTorch’s `CLANGFORMAT` initializer does not support native Windows.
```

三处值得照做：Summary 只有前后两句；AI 做了什么写在单独的一栏；没跑成的 lint 照实写出来，连原因一起。对应的日志条目：

| 项 | 内容 |
|---|---|
| 标题 | Clarify custom_op error for unknown mutations with an explicit schema |
| 关联 | #208044，带 `actionable` 标签 |
| diff | `torch/_library/custom_ops.py`（+8 −2）、`test/test_custom_ops.py`（+15） |
| 测试 | 断言抛出 `ValueError`，并且报错里说清要传哪些参数名 |
| 标签 | 作者自己加：`@pytorchbot label "release notes: python_frontend"` |
| review | 自动 review 无阻塞问题，一位 maintainer 批准，没有来回修改 |
| 合入 | 作者评论 `@pytorchbot merge`，机器人补 `ciflow/trunk`，4 个多小时后合入 |
| 进入版本 | 晚于 2.16 切分支，等 2.17 |

Table: PyTorch #208339 的日志条目

### 3. 样例二：vLLM #47272

问题是 KV cache 里有一个 block 永远保留不用，启动检查却按全部 block 算容量，正好卡在边界上的配置能启动，请求却永远跑不完。这个 PR 开在 2026-07-01，用的是当时的模板（Purpose / Test Plan / Test Result），节选如下：

```markdown title="vLLM #47272 的 PR 描述（节选，旧模板）"
## Purpose

Fixes #35541 (still not fully resolved).

That issue was previously addressed by #41069, which made the startup capacity check account for `num_gpu_blocks_override`. However, #41069 validates against the **total** block count, so the exact-boundary case […] still passes at startup and then hangs at runtime. […]

### Why it hangs

With `block_size=16`, 50 total blocks -> 49 usable (784 tokens), and `max_model_len=800` (needs 50 blocks):

1. Startup: needed = 50, total = 50 -> the check passes.
2. A prompt fits in the 49 usable blocks and starts decoding.
3. When the length crosses 784 tokens it needs a 50th block; only 49 are usable, so `allocate_slots()` returns `None`.
[…]

## The fix

In `get_kv_cache_configs`, reserve one block (the null block) in the capacity used by the admission check and auto-fit, while allocation keeps using the full memory. […]

## Test Plan

    pytest tests/v1/core/test_kv_cache_utils.py -k reserves_null_block

## Test Result

- Reproduction — before: hangs at 0 tok/s; after: raises at startup with `ValueError: ... max seq len (800) ... estimated maximum model length is 784` (= 49 usable blocks × 16).
- New unit tests cover the boundary for both the override and the memory-derived paths; […]

## Not a duplicate

#41069 (merged) is override-only and validates against the total block count, leaving the null-block boundary unfixed. […]

---

AI assistance (Claude Code) was used to investigate and draft this change; all changed lines were reviewed and the tests were run locally as described above.
```

放进现在的模板，各段的位置是：

| 描述里的内容 | 现在的模板 |
|---|---|
| Purpose 与 Why it hangs：问题、根因、六步推演 | Motivation。根因分析现在是明确要求 |
| The fix | Modifications |
| Test Plan 与 Test Result | Result。还要补 pytest 最后那行汇总和跑测试时的 commit SHA |
| Not a duplicate 与 AI 声明 | 仍然要写，用了 AI 的 PR 四项必填；checklist 里勾选用了 AI |
| 最小复现（节选里省略了） | Details |

Table: #47272 的描述放进 vLLM 现在的模板

它的 CI 记录与 review 往返，按模板填出来是这样（北京时间）：

| push | 触发方式 | 结果 | 红的是不是自己的（依据） |
|---|---|---|---|
| 第一次全量 | 08-20 06:45，reviewer 批准后发 `/ci run` | 6 个 job 红 | 是。三个测试套件各在两种硬件上跑，都把 KV cache 正好配在边界上 |
| 改了三个测试的配置之后 | 08-20 09:38，作者自己发 `/ci run` | 绿，10:49 合入 | — |

Table: #47272 的 CI 记录

| 轮次 | 日期 | 谁 | 意见 | 类型 | 回应 | 状态 |
|---|---|---|---|---|---|---|
| 1 | 08-16 | 一位用户 | 在混合模型上复现了同一个边界，并指出运行时还有一类相近的问题，另开了 PR | 争 | 感谢复现；说明这个 PR 只管启动时的容量，范围不扩大 | 各管各的 |
| 2 | 08-18 | reviewer | "The auto-fit path skips the reservation"，建议把减法提到分支上面，两条路径都覆盖 | 改 | "Applied as suggested"，补第三个测试，附端到端验证的结果 | 已改 |
| 3 | 08-20 | 同一位 reviewer | 批准 | — | 看 CI，处理 6 个红 | 合入 |

Table: #47272 的 review 往返记录

第 1 轮的「争」有依据：对方提的问题真实存在，但不属于这个 PR 的那一件事。一个 PR 的记录里如果「争」占了多数，通常说明选题或方向阶段就有问题。

### 4. 合入之后，哪些东西还在

一个 PR 交出十来样东西，寿命差得很远：

| 你交出的东西 | 它替 reviewer 回答什么 | 合入之后 | 谁会再读它 |
|---|---|---|---|
| 本地 lint 与测试的输出 | 让 CI 的第一道门能过 | 不提交，下一次 rebase 就作废 | 没有人 |
| CI 的红绿 | 有没有把别的东西弄坏 | 到下一次 push 为止；vLLM 的新 commit 不自动重跑 | ^^ |
| `ciflow/*` 标签（PyTorch） | 手动拉起某一组任务 | 合入即失效 | ^^ |
| `ready` 标签（vLLM） | 让 CI 能跑、让 committer 能合 | ^^ | ^^ |
| CLA / DCO 签名 | 法律上能不能收这段代码 | CLA 签一次管以后所有 PR<br/>DCO 是每个 commit 一行，跟着 commit 留下 | 机器人 |
| benchmark 数字 | 值不值得改 | 留在 PR 描述里 | 几乎没有人，不会有人替你重跑 |
| PR 描述 | 为什么改、怎么验证的 | 留在 PR 页；PyTorch 另有一份拷贝进 commit 正文 | 顺着 commit 里的链接回来的人 |
| review 对话 | 这个人可信吗、意见有没有被处理 | 留在 PR 页 | 想学这个项目在守什么的人 |
| `release notes:` / `topic: not user facing` 标签 | 这次改动要不要写进发布说明 | 留在 PR 上，发布时用它生成 release note | 发布流程 |
| diff | 改了什么、是不是只改了这一件 | 进仓库 | 下一个读这段代码的人 |
| 测试 | 怎么证明它对、以后怎么防回归 | ^^ | 每一次 CI，以及想知道这个函数该有什么行为的人 |
| commit message | — | ^^ | 读历史的人第一眼看到的就是它 |

Table: 一个 PR 交出的东西，合入之后还在不在

**说明**：

1. **进仓库的只有三样**：diff、测试、commit message。其余的决定这三样能不能进去，价值在合入那一刻结清。所以描述和 CI 状态写清楚就够，测试和 commit message 值得多花半小时。
2. **不进仓库的里面，`release notes:` 标签还有下游用途**：合入时它是硬条件，发布时又用来生成 release note。漏了它会被拒，是因为下一道工序要用它。
3. **它和十分钟那张表互为补充**：那张按「reviewer 第几分钟问什么」排，这张按「他问完之后这东西还留不留」排。提交前两张都过一遍：每一行都有东西吗，长寿的那几行写准了吗。

## 十五、本文小结

### 1. 要点回顾：可合入的改动

- **最小 diff**：一个 PR 一件事。PyTorch 超过 1500 行 CI 失败；vLLM 超过 500 行的架构改动先 RFC，最多 6 个 open PR。拆分时，有写权限用 ghstack，没有就顺序开
- **测试**：修复前失败、修复后通过，两份输出都贴
  - PyTorch：`TestCase` / `run_tests` / `@parametrize` / `instantiate_device_type_tests`
  - vLLM：pytest，规则在 `tests/AGENTS.md`；kernel 用 `torch.library.opcheck`；影响输出的改动跑评测
- **benchmark**：基线、对比、硬件、shape、命令，加一个不利的情况。vLLM 的 kernel 脚本放 `benchmarks/kernels/`，端到端用 `vllm bench`
- **lint**：PyTorch 用 `spin fixlint`，vLLM 用 `pre-commit run --all-files`；都是合入的必过项
- **AI 政策**：PyTorch 的 Summary 只许人写，AI 内容放 Agent details；vLLM 用了 AI 要写四项；两边都不收全自主 agent 的 PR，每一行都要能自己解释
- **描述**：PyTorch 要关联 `actionable` issue 或写明支持的 maintainer；vLLM 是 Motivation / Modifications / Result，标题以方括号标签开头
- **签名**：CLA 签一次；DCO 每个 commit 一行，漏签用 `git rebase --signoff` 补
- **CI**
  - PyTorch：PR 自动跑 `pull` + `Lint`，首次贡献者要等批准；其余靠 `ciflow/*` 标签
  - vLLM：按 `source_file_dependencies` 选 step；`/ci run` 要有人放行，分支要跟上目标分支，push 后要重新发
- **读日志**：没跑 → main 也红 → 偶发 → 自己的，按顺序排除。灰色是没跑，不是通过
- **review**：PyTorch 先过自动 review 才轮到人；意见分改、争、问三种，每条都要回
- **合入**
  - PyTorch：`@pytorchbot merge` 查全局暂停、批准人、标签、check；同一条规则要既匹配全部文件、又有对的批准人
  - vLLM：DCO、Buildkite、pre-commit 必过加一个批准，由 committer squash merge
- **进版本**：看合入时发布分支切了没有；切了以后只收修复，不收新功能
- **被拒**：方向（放弃，回 issue）/ 时机（保留分支，等）/ 做法（改）；只有第三类值得改了再提

### 2. 两个项目对照

| 环节 | PyTorch v2.16.0 | vLLM v0.35.0 |
|---|---|---|
| 规则文件 | CONTRIBUTING.md + AI_POLICY.md + GitHub wiki | docs/contributing/README.md + AGENTS.md + tests/AGENTS.md |
| 体积 | 1500 行 CI 硬上限 | 500 行 RFC 线；6 个 open PR 上限 |
| 拆分 | ghstack 或原生 stack，要写权限；没有就顺序开 | 顺序开 PR |
| 测试 | unittest 体系 + 设备泛化装饰器 | pytest + tests/AGENTS.md；要贴修复前失败的输出 |
| benchmark | 模板 checklist；benchmarks/ 按子系统 | benchmarks/kernels/ + vllm bench |
| lint | lintrunner，用 spin 手动跑 | pre-commit，commit 时自动跑 |
| 描述 | 关联 issue + 简短的 Summary | Motivation / Modifications / Result + 方括号标签 |
| 签名 | CLA 一次 | DCO 每个 commit |
| CI | 推送即跑，ciflow 标签加跑；首次贡献等批准 | /ci run 按需，按文件选 step；要人放行 |
| 日志 | HUD + Dr. CI | Buildkite 公开日志 + Dashboard + 脚本 |
| review | 先自动 review，再人看；超过一周可催 | 人直接看；7 天可催 |
| 合入 | 作者评论，机器人按 merge_rules 检查 | committer squash merge |
| 发布 | 约 2 个月一版 | 约 2 周一版 |
| 过期 | 60 天 + 30 天 | 90 天 + 30 天 |
| AI | 防 AI 文字污染讨论 | 防琐碎 PR 淹没队列 |

Table: 两个项目逐环节对照

### 3. 文件位置表

| 项目 | 路径 | 查什么 |
|---|---|---|
| PyTorch | `CONTRIBUTING.md` | "PR lifecycle"、"Why was my issue or PR closed?"、"AI-Assisted Development"、"Spin"、"Unit testing"、"Skip CI while iterating"、"Keep PR stacks small"、"Merging your Change"、"GreenLight"、"CI failure tips" |
|  | `AI_POLICY.md`、`AGENTS.md` | AI 政策；给 agent 的指令、commit message 要求、ghstack 规则 |
|  | `.github/PULL_REQUEST_TEMPLATE.md` | PR 模板 |
|  | `.agents/skills/pr-review/SKILL.md` | 自动 review 用的规则 |
|  | `.lintrunner.toml`；`pyproject.toml` 的 `[tool.spin.commands]` | linter 清单；spin 子命令 |
|  | `.github/scripts/pr-sanity-check.sh` | 1500 行上限 |
|  | `.github/workflows/{pull,trunk,periodic,slow,inductor,lint}.yml` | 各 workflow 的触发条件 |
|  | `.github/pytorch-probot.yml`；`.github/labeler.yml` | 有效的 ciflow 标签；按路径打标签 |
|  | `.github/merge_rules.yaml` | 谁的批准算数、哪些 check 必过 |
|  | `CODEOWNERS`（由 `OWNERSHIP.yaml` 生成） | 谁会被请来 review |
|  | `.github/scripts/trymerge.py`、`label_utils.py` | 合入检查：`find_matching_merge_rule`、`check_for_sev`、`ensure_mergeable_labels` |
|  | `torch/testing/_internal/common_utils.py`、`common_device_type.py`、`opinfo/core.py` | 测试基类与装饰器、`OpInfo` |
|  | `test/run_test.py`、`test/cpp/`、`benchmarks/`、`tools/testing/` | 测试入口、C++ 测试、benchmark、测试选择 |
|  | `RELEASE.md` | 发布日程、cherry-pick |
| vLLM | `docs/contributing/README.md` | "Linting"、"Testing"、"DCO and Signed-off-by"、"AI Assisted Contributions"、"PR Title and Classification"、"Adding or Changing Kernels"、"Notes for Large Changes"、"What to Expect for the Reviews"、"Pull Request Limits and Escalation" |
|  | `AGENTS.md`、`docs/contributing/agent-workflow.md` | 贡献政策；AI PR 描述的四项必填 |
|  | `tests/AGENTS.md`、`docs/contributing/model/tests.md` | 怎样写测试；模型测试 |
|  | `.agents/skills/pr-checklist/SKILL.md` | 提 PR 前的自查 |
|  | `.github/PULL_REQUEST_TEMPLATE.md`、`DCO` | PR 模板；DCO 协议文本 |
|  | `.pre-commit-config.yaml`、`tools/pre_commit/` | hook 清单与脚本 |
|  | `.buildkite/test_areas/*.yaml`、`.buildkite/ci_config.yaml` | step 与依赖路径；改了就全跑的文件 |
|  | `.buildkite/scripts/{ci-fetch-log,ci-clean-log,rerun-test}.sh` | 拉日志、清洗、循环重跑 |
|  | `.github/workflows/scripts/run_ci_command.py` | `/ci` 命令的解析与授权 |
|  | `.github/workflows/{pre-commit,_reusable-pre-commit,new_pr_bot,add_label_automerge,stale}.yml` | pre-commit 门槛、欢迎评论、auto-merge 加 `ready`、stale |
|  | `.github/mergify.yml`、`.github/CODEOWNERS` | 自动标签与留言；review 请求 |
|  | `docs/contributing/ci/failures.md` | CI 失败怎样归因、开 issue |
|  | `docs/contributing/{release_process,deprecation_policy,profiling}.md` | 发布与 cherry-pick、弃用政策、profile |
|  | `benchmarks/kernels/`、`vllm/benchmarks/` | kernel benchmark；`vllm bench` 的实现 |

Table: 本篇涉及的文件位置

### 4. 贡献日志本篇增量

一页「PR 草稿与往返记录」：元信息 · diff 摘要表 · 测试清单 · benchmark 表与命令 · 本地检查记录 · 描述初稿 · CI 记录 · review 往返 · 结局。到本篇结束，这一页对应的 PR 应该已经真实提交。

[《两个真实 PR 的完整走读》](/two-real-prs-pytorch-and-vllm.html)把这些环节放到两个已经合入的 PR 上，从 issue 一路看到进入哪个版本。换一个没贡献过的项目，怎样自己查出这些规则，见[《读懂一个新项目的贡献规则——以 SGLang 为例》](/reading-contribution-rules-of-a-new-project.html)。

## 十六、自测

1. PyTorch 的 PR 超过 1500 行会怎样？外部贡献者应该怎样拆？

   <details markdown="1"><summary>答案</summary>

   `pr-sanity-check.sh` 直接失败，生成文件不算在内。拆成一串各自可合入的小 PR，前一个合入以后，再从新的 main 开下一个；ghstack 要把分支推到 `pytorch/pytorch`，没有写权限用不了。

   </details>

2. 第一次给 vLLM 提 PR，检查页一片灰色，说明什么？接下来由谁做什么？

   <details markdown="1"><summary>答案</summary>

   说明什么都没跑，不是通过。pre-commit 要 `verified` / `ready` 标签，或作者已有至少 4 个合入的 PR；测试要由有写权限的 reviewer 发 `/ci run`、approve 或打 `ready`。放行之后，作者本人才能发 `/ci run`，而且每次 push 之后都要再发。

   </details>

3. 你修了 vLLM 的一个 bug，新测试通过了。描述里还缺什么证据？

   <details markdown="1"><summary>答案</summary>

   缺修复前的失败。在 base commit 上跑同一个测试，确认它因为 issue 报告的原因失败，把两次的命令和输出都贴出来，并附跑测试时的 commit SHA。根因写在 Motivation 里。

   </details>

4. PyTorch 的 PR 改了两个文件。文件甲对应规则 1，文件乙对应规则 2，两条规则的负责人都批准了，CI 全绿。能合入吗？

   <details markdown="1"><summary>答案</summary>

   如果没有哪条按路径的规则同时覆盖两个文件，就不能：同一条规则要匹配全部文件，并且有它名单里的人批准，两条规则不能拼起来用。除非两位负责人里有人也在 `'*'` 兜底规则的名单里。出路是请兜底规则里的人批准，或者拆成两个 PR。

   </details>

5. CI 红了一个测试，main 上同一个任务是绿的，重跑还是红，失败的测试在你没改过的模块。下一步做什么？

   <details markdown="1"><summary>答案</summary>

   先读 traceback，看调用链有没有经过这次 diff。#47272 的 6 个红看上去都在别的测试套件里，根因却是新加的检查拒绝了那些测试的配置。确实不经过，再查分支是否落后太多，把证据写在 PR 里问 reviewer；不要 skip 那个测试。

   </details>

6. PyTorch 的 EasyCLA 与 vLLM 的 DCO 各要求什么？漏了怎样补？

   <details markdown="1"><summary>答案</summary>

   EasyCLA：签一次协议，以后的 PR 都有效，补签之后已有的 commit 不用改。DCO：每个 commit 带一行 `Signed-off-by`，漏了用 `git rebase --signoff upstream/main` 重写历史，再 force push；装上 `signoff-commit` 钩子就不会漏。

   </details>

7. 一个新功能在 12 月 11 日合入 PyTorch 的 main，12 月 18 日发布的 2.16.0 里有它吗？能不能申请 cherry-pick？

   <details markdown="1"><summary>答案</summary>

   没有。2.16 的发布分支在 11 月 30 日就切出去了。也不能 cherry-pick：切分支以后只收回归修复、严重问题、最近新功能的修复和文档，新功能等 2.17。

   </details>

[^q0]: 四件事：改了什么、是不是只改了这一件事；为什么改、怎么验证的；怎么证明对、以后怎么防回归；有没有把别的东西弄坏。PR 的四个部分各替他回答一个（下一条）。做到了，reviewer 的十分钟就花在判断设计上，不花在找信息上。签名是门票：PyTorch 的 EasyCLA 签一次，vLLM 的 DCO 每个 commit 一行。详见[第十三章](#十三回答核心问题reviewer-的十分钟)。
[^q1]: **diff 回答「改了什么、是不是只改了这一件事」**：一个 PR 一件事，PyTorch 超过 1500 行 CI 失败，vLLM 超过 500 行的架构改动先有 RFC；lint 干净，reviewer 就不用看格式（[第二章](#二最小-diff一个-pr-只做一件事)、[第五章](#五本地-lint合入的必过项)）。**描述回答「为什么改、怎么验证的」**：PyTorch 关联 `actionable` issue 或写明支持的 maintainer，加一段人写的 Summary；vLLM 写 Motivation / Modifications / Result；性能改动附基线、硬件、shape、命令和不利的情况（[第四章](#四benchmark性能改动必须带数字)、[第七章](#七pr-描述与签名)）。**测试回答「怎么证明对、以后怎么防回归」**：同一个测试，修复前失败、修复后通过，两份输出都贴（[第三章](#三测试改动必须带测试)）。**CI 状态回答「没有把别的东西弄坏」**：PyTorch 的 PR 自动跑 `pull` + `Lint`，更重的靠 `ciflow/*` 标签；vLLM 要有人发 `/ci run`，只跑和改动文件相关的 step；灰色是没跑，不是通过（[第八章](#八ci-矩阵什么会跑谁能放行)、[第九章](#九读-ci-日志是自己的问题吗)）。
