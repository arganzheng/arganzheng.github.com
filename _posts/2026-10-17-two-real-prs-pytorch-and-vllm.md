---
layout: post
series: contributing-to-ai-infra-open-source
title: "AI-Infra 开源贡献指南（04）：两个真实 PR 的完整走读——PyTorch 与 vLLM"
subtitle: "Two Real Pull Requests, End to End: One in PyTorch, One in vLLM"
tags: [Open Source, PyTorch, vLLM, AI, AI-Infra]
catalog: true
updated: 2026-12-31
date: 2026-10-17
---

> **更新 @2026-12-31**：本文所在系列按学习地图的阅读顺序排到这个日期，版本没有回退：文中引用的 vLLM v0.35.0、PyTorch v2.16.0 发布于本文日期之后。

目录怎么读、标签怎么看、PR 怎么写、CI 怎么跑，这些规则可以一条一条学会。但真正开一个 PR 的时候，它们是排在一条时间线上发生的：哪一步会卡多久、reviewer 的第一条评论通常关于什么、"改了再提"要往返几次、合入之后什么时候才算进了版本，规则里都没有写。

本篇选两个已经合入的真实 PR，PyTorch 一个、vLLM 一个，从 issue 开始，到讨论、实现、测试、CI、review、合入、进入哪个版本，逐步走读。每一步都用 `gh` CLI 从 GitHub 取真实材料：PR 描述、diff、每一条 review 评论及其时间、每一次 CI 触发与失败、每一个标签是谁在什么时候打的。引用的评论都标注 handle 与日期，时间和数字都能用 `gh pr view` / `gh api` 复核。

两个 PR 都不大：PyTorch 的那个改了一个文件、加了 104 行；vLLM 的那个改了六个文件、加 109 行删 16 行。一个从 issue 到合入用了一个月，PR 本身开了五天；另一个 PR 开了五十天，前四十七天没有 maintainer 评论。这就是本篇要回答的核心问题：

> **两个都是"小"PR，却一个用了一个月、一个用了五十天。时间花在哪里了？[^q0] 哪些可以省，哪些是这个项目的正常成本？[^q1] 他们的做法，第一次贡献的人能照做哪些？[^q2]**

**数据与版本**：两个 PR 的描述、评论、标签和时间戳来自 GitHub，2026-12-30 重新核对过；CI 检查的条数是 2026-09-07 查到的，之后 GitHub 清理过一部分检查记录，现在查到的会少一些。时间一律换算成北京时间（`gh` 返回的是 UTC，要加 8 小时）。代码分两个时间点：合入时的样子，以及它在 PyTorch v2.16.0、vLLM v0.35.0 里现在的样子。

## 一、总览

两个 PR 的作者和流程都不一样，所以先交代怎么选出它们，再按同样的七个阶段各走一遍。走完之后，时间戳排成时间线，才能回答时间去了哪里；最后再问哪些做法靠的是权限，哪些人人都能照做。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440}}}%%
%% 图：本篇主线：选出两个 PR，按七个阶段各走读一遍，算出时间去了哪里，再分出新人能照做的部分
flowchart TB
    S["<b>选择两个 PR（第二章）</b><br/>• vLLM #47272：作者第一次给 vLLM 提 PR<br/>• PyTorch #185344：作者提过两百多个 PR<br/>• 选取标准与怎样查到它们"]
    subgraph W1["两次走读：同样七个阶段，看规则怎样一步步发生（第三、四章）"]
        direction TB
        A["<b>走读一：PyTorch #185344（第三章）</b><br/>• 起点：issue 里写好了要测哪些 dtype、batch 和 GPU<br/>• diff：同一个 LU 分解，什么形状交给哪个库<br/>• 数据：3792 个点选对 97.5%，选错最多慢 1.81 倍<br/>• 合入之后：自定义 kernel 接管了大部分形状"]
        B["<b>走读二：vLLM #47272（第四章）</b><br/>• 起点：能启动，请求却永远跑不完<br/>• diff：检查时少算一个保留的 null block<br/>• CI：6 个失败都是自己引入的<br/>• 合入之后：没赶上 v0.28.0，进了 v0.29.0"]
        A -->|"同样七个阶段，换一个项目"| B
    end
    T["<b>时间去了哪里（第五章）</b><br/>• PyTorch：时间主要在数据和验证<br/>• vLLM：47 天没有 maintainer 评论<br/>• GitHub 上看不见的时间，只有自己记得"]
    N["<b>新人能照做哪些（第六章）</b><br/>• 两个走读逐环节对照<br/>• 靠写权限的：打 ciflow 标签直接起 CI、merge -i<br/>• 人人能做的：查重、写清边界、点名问一位 reviewer"]
    R["<b>贡献日志：复盘模板（第七章）</b><br/>• 按走读的格式复盘自己的 PR<br/>• 合入当天就写，几周后记不清"]
    S -->|"一个算子级，一个系统级"| A
    B -->|"把时间戳排成时间线"| T
    T -->|"哪些能省，要看自己有什么权限"| N
    N -->|"轮到自己的 PR"| R
    classDef pick fill:#fff3e0,stroke:#b45309;
    classDef walk fill:#e3f2fd,stroke:#1565c0;
    classDef time fill:#e8f5e9,stroke:#2e7d32;
    classDef who fill:#f3e5f5,stroke:#7b1fa2;
    classDef log fill:#f5f5f5,stroke:#616161;
    class S pick;
    class A,B walk;
    class T time;
    class N who;
    class R log;
```

**说明**：

- **选择两个 PR**：怎样用 `gh` 查到已合入的 PR，为什么留下这两个，两位作者的身份差在哪（[第二章](#二选择两个-pr)）。
- **走读一**：PyTorch #185344 改 CUDA 上 LU 分解选用哪个库的规则，附 3792 个采样点的验证表，5 天合入（[第三章](#三走读一pytorch-185344)）。
- **走读二**：vLLM #47272 修启动时的 KV cache 容量检查，47 天才等到第一条 maintainer 意见，之后两天合入（[第四章](#四走读二vllm-47272)）。
- **时间去了哪里**：两条时间线，等待、往返、CI、作者自己的工作各占多少（[第五章](#五核心问题时间去了哪里)）。
- **新人能照做哪些**：逐环节对照，分出靠权限的和不靠权限的（[第六章](#六新人能照做哪些)）。
- **复盘模板**：贡献日志的最后一页（[第七章](#七贡献日志复盘模板)）。

走读一个 PR，就是把它拆成七个阶段，每个阶段只问一个问题，并且用一条能重复执行的命令取答案：

| 阶段 | 问题 | 数据来源（gh / git） |
|---|---|---|
| 起点 | 它回应的是哪个 issue / RFC？之前谁讨论过？ | `gh issue view N --comments`；PR 描述里的 `Fixes #` |
| 阅读 | 作者必须读懂哪些文件？怎么找到它们？ | `gh pr view N --json files`；`rg` 在检出里追符号 |
| diff | 改了什么、为什么这样改、避开了什么更大的改法？ | `gh pr diff N` |
| 测试与数据 | 加了什么测试、放在哪、数字怎么呈现？ | diff 里的 `test/` 与 `tests/` 文件；PR 描述里的表格 |
| CI | 跑了哪些任务、失败了什么、怎么处理的？ | `gh pr checks N`；`gh api .../actions/runs?head_sha=` |
| review | reviewer 问了什么、改了什么、什么维持原样？ | `gh api .../pulls/N/reviews` 与 `/comments`；`/commits` |
| 合入之后 | 进了哪个版本？有没有后续改动或 revert？ | `git tag --contains <sha>`；`gh pr list --search "N"` |

Table: 走读 PR 的七个阶段与数据来源

两个 PR 的基本情况：

| 项 | PyTorch #185344 | vLLM #47272 |
|---|---|---|
| 标题 | [torch.linalg.lu: improve heuristics for the cuSOLVER vs cuBLAS switch](https://github.com/pytorch/pytorch/pull/185344) | [\[Bugfix\]\[Core\] Reserve the KV null block when validating max\_model\_len](https://github.com/vllm-project/vllm/pull/47272) |
| 作者 | @nikitaved，有写权限的长期贡献者 | @92hyungjun，第一次给 vLLM 提 PR |
| 类型 | 算子级：性能 | 系统级：正确性 |
| 规模 | 1 个文件，+104 −0 | 6 个文件，+109 −16 |
| 前置 issue | #181999，2026-04-30 开出 | #35541，2026-02-28 开出 |
| PR 开出 → 合入 | 05-27 16:33 → 06-01 22:23 | 07-01 16:51 → 08-20 10:49 |

Table: 两个 PR 的基本情况

## 二、选择两个 PR

### 1. 选取标准

选的时候看四条：规模适中、流程完整、有代表性、两个的类型互补。落成可查询的条件：

| 条件 | PyTorch | vLLM |
|---|---|---|
| 合入时间 | 2026-03-01 至 2026-09-07 | 同 |
| diff 规模 | 约 50–500 行 | 同 |
| 关联 issue / RFC | 描述含 `Fixes #`；commit 含 `Pull Request resolved` | 描述含 `Fixes #` / `Closes #`，或 RFC 链接 |
| 至少一轮导致代码改动的 review | `/reviews` 与 `/comments` 有 maintainer 意见，且其后有新 commit | 同 |
| 项目流程要素 | ghstack（commit 含 `ghstack-poisoned` / `ghstack-source-id`）或 `@pytorchbot merge`<br/>`module:` 标签<br/>`gh pr checks` 有多个 workflow | 标题前缀<br/>按模板写的描述<br/>`Signed-off-by`<br/>Buildkite<br/>`ready` 标签 |
| 类型 | 一个算子 / kernel 级、PR 里有 benchmark 数字 | 一个系统 / 接口级、有端到端验证 |

Table: 选取 PR 的可查询条件

### 2. 怎样查到已合入的 PR

PyTorch 有一个容易踩的坑：`@pytorchbot merge` 把 PR 的 commit 直接推到 main，然后**关闭** PR，GitHub 上显示的是 closed 而不是 merged。所以 `gh pr list --state merged` 在 PyTorch 上只能查到 release 分支上少数几个用 GitHub 按钮合入的 PR，要按 `Merged` 标签查：

```bash title="按 Merged 标签查 PyTorch 已合入 PR"
# 任意目录执行
gh pr list --repo pytorch/pytorch --state closed \
  --search 'label:Merged label:"module: cuda" closed:2026-03-01..2026-09-07 -author:app/pytorch-bot' \
  --limit 200 --json number,title,additions,deletions,labels,closedAt,author
```

在结果里按 `additions + deletions` 过滤到 40–500 行，得到十几个候选；再逐个看描述里有没有 `Fixes`、review 之后有没有新 commit：

```bash title="逐个查看候选 PR 的描述、reviews、commits"
gh pr view 185344 --repo pytorch/pytorch --json body,createdAt,closedAt,files,commits,reviews,comments
gh api repos/pytorch/pytorch/pulls/185344/comments --jq '.[] | "\(.created_at) @\(.user.login) \(.body)"'
gh api repos/pytorch/pytorch/pulls/185344/commits --jq '.[] | "\(.commit.author.date) \(.commit.message)"'
```

vLLM 用 GitHub 自己的合并，`--state merged` 有效，加上 `label:ready` 与标题前缀过滤：

```bash title="查 vLLM 已合入 PR"
gh pr list --repo vllm-project/vllm --state merged \
  --search 'is:merged merged:2026-03-01..2026-09-07 label:ready "[Core]" in:title fixes in:body' \
  --limit 100 --json number,title,additions,deletions,labels,mergedAt,author
```

### 3. 为什么留下这两个

- **PyTorch #185344**：用了 ghstack，有 `Fixes #181999`、三个 `module:` 标签、`ciflow/trunk` 和 benchmark 数据；三条行内意见都带来了改动；`@pytorchbot merge` 失败后用 `merge -i` 合入，过程完整。
- **vLLM #47272**：标题前缀、签名、`ready` 标签、两次 `/ci run` 齐全；六个 CI 任务失败后修好；maintainer 一条带代码的意见扩大了修复范围；社区成员开了相邻的 PR，又主动关闭。它的时间线极不均匀，正好用来回答核心问题。

> [!NOTE] 落选的候选，以及落选的原因
>
> PyTorch 侧另外看了四个：
>
> - #188110：显存分配器在 OOM 前先归还空闲显存再重试，有测试和吞吐图，review 带来两处修改；但描述里没有关联任何 issue。
> - #175374：分配器的 `is_graph_capture` 标志，有 `Fixes`、有测试；但只剩一个 squash 后的 commit，看不出 review 前后改了什么。
> - #175898：`cholesky_solve` 批量性能，有 benchmark 表和测试；但关联的是另一个 PR 而不是 issue，创建时间也早于范围。
> - #180090：autograd 在 CUDA graph 捕获期间的 stream 引用；review 三十多轮，走读太长。
>
> vLLM 侧另外看了三个：
>
> - #47165：把不可处理的图片 URL 从 500 改成 422，流程完整，但描述没有按模板写。
> - #49206（优先级调度静默跳过请求）与 #54962（<span class="inline-tip" data-tip="pipeline parallelism，模型按层切到不同卡上">PP</span> 的 tensor 发送等待）：条件都符合，但 review 只有很短的一轮。

### 4. 两位作者的身份不一样

读走读之前要先知道这一点，否则容易把靠权限的做法当成通用做法：

| 作者 | 提过多少 PR | 权限 | 走读里要留意什么 |
|---|---|---|---|
| @nikitaved（PyTorch） | 251 个 | GitHub 标为 COLLABORATOR，有写权限 | 自己打 `ciflow/trunk`、发 `merge -i`、接一个没有 `actionable` 标签的 issue，新人都不能直接照做 |
| @92hyungjun（vLLM） | 1 个，就是这一个 | 外部贡献者 | 他做的每一步，新人都能做 |

Table: 两位作者的身份（2026-12-30 查询）

提过多少 PR 用这条命令查：`gh api "search/issues?q=repo:pytorch/pytorch+author:nikitaved+is:pr" --jq .total_count`。

### 5. 两条放宽的标准

- **PyTorch #185344 没有新增测试**。它在两个结果都正确的库之间换了切换点，正确性由 `test/test_linalg.py` 里的 `test_linalg_lu_family` 等用例保证，PR 用 3792 个采样点的验证表说明选得准不准。
- **两个 PR 都没有 RFC**。两个都是 issue 驱动的小改动，本来就不该走 RFC：vLLM 只对核心代码超过 500 行的架构改动要求 RFC。

## 三、走读一：PyTorch #185344

### 1. 先认识几个名字

**LU 分解**把一个方阵 A 拆成下三角阵 L 和上三角阵 U，解方程组 `Ax = b` 就变成先解一个下三角方程、再解一个上三角方程，两步都只要逐行代入。用一个 2 × 2 的例子：

```text title="一个 2 × 2 的 LU 分解"
A = [4 3]    先交换两行，把较大的 8 换到左上角（这一步叫选主元）
    [8 8]

    [8 8]    第 2 行减去 0.5 × 第 1 行：[4 3] − 0.5 × [8 8] = [0 −1]
    [4 3]

L = [1   0]   U = [8  8]   验算：0.5 × [8 8] + [0 −1] = [4 3]
    [0.5 1]       [0 −1]
```

`torch.linalg.solve`、`torch.linalg.det` 在 CUDA 上都要先做这一步。输入常常是一批矩阵，形状 `(batch, n, n)`。NVIDIA 有两个库能做，PyTorch 要替用户选一个：

| 选择 | 怎么算一批矩阵 | 什么时候快 |
|---|---|---|
| cuBLAS 的 batched 接口 | 整批一次启动，所有矩阵一起算；只支持方阵 | 矩阵小、batch 大 |
| cuSOLVER，外面套一个循环 | 一个一个算，batch 有多大就调用多少次 | 矩阵大、batch 小 |

Table: LU 分解的两个库各在什么时候快

还有第三个库 MAGMA。#185344 合入时，带 MAGMA 的构建默认把较大的批量方阵交给它，走不到这个 PR 改的规则；issue 的复现也注明了用 `USE_MAGMA=0` 构建。

### 2. 起点

issue #181999 由 @IvanYashchuk 于 2026-04-30 16:21 开出，标题 "CUDA linalg: replace hard LU M >= 512 cuSOLVER cutoff with batch-aware heuristic"。它指出 PyTorch 选库的条件是写死的：`n ≥ 512` 就用 cuSOLVER，不管 batch 多大。

issue 附了复现脚本和一张在 RTX 6000 Ada 上的实测表（`torch.linalg.solve_ex`，float32）：

| batch | n=511（走 cuBLAS） | n=512（走 cuSOLVER） |
|---:|---:|---:|
| 8 | 7.1 ms | 6.7 ms |
| 32 | 7.1 ms | 25.4 ms |
| 128 | 9.5 ms | 100.1 ms |

Table: issue #181999 的实测：n 从 511 变成 512，耗时怎样变

batch=128 时，矩阵只大了一行一列，耗时变成十倍。issue 的判断是："The right cutoff is a performance heuristic, and it depends strongly on batch size."

这个 issue 还写好了改之前至少要测什么："Before changing the heuristic, we should benchmark at least"，后面列了：

- dtype：float32、float64、complex64、complex128
- batch：1、2、4、8、16、32、64、128
- 矩阵大小：交叉点附近，特别是 511、512、513
- GPU：Ampere / Hopper / Blackwell 至少一种，加上已有的 Ada 结果
- CUDA 版本，以及 `lu_factor_ex` 之外再测一个调用方

这份清单就是验收条件，动手的人不用猜 reviewer 要什么数据。

**这个 issue 没有 `actionable` 标签**。标签是 `module: performance`、`module: cuda`、`module: cublas`、`module: linear algebra`、`triaged`、`enhancement`、`bot-triaged`。报告者是 linalg 模块的 maintainer，`.github/merge_rules.yaml` 的 "Linear Algebra" 规则里他有批准权；PR 作者是同一领域的长期贡献者，由熟人直接接走。按现在的规则，没有写权限的人对这样的 issue 直接开 PR，会被自动关闭，除非描述里写明哪位 maintainer 事先同意了。标签各代表什么，见[《找到切入点》](/finding-your-entry-point-in-open-source.html)。

issue 下的讨论只有两条。05-27 @christopher-hesse 问："Shouldn't cuBLAS pick the best approach on the current hardware/dtypes/shapes so no heuristic is needed in PyTorch?"，@IvanYashchuk 同日回答：cuBLAS 与 cuSOLVER 没有统一的 LU 接口，批量和非批量分属两个库，所以只能在 PyTorch 侧选。"为什么不让库自己选"已经在 issue 里答过，PR 描述就不必再解释。

### 3. 阅读

要做这个改动，作者需要确认三件事：

1. 切换点在哪个函数里
2. 两个库各自由哪个函数调用、在哪个文件
3. 有没有用户可控的开关会绕过这个选择

从 Python API 名追到 CUDA 实现，五条命令：

```bash title="从 linalg_lu_factor_ex 追到 CUDA 实现"
# 在 pytorch/ 根目录执行
# 1. API 名 → native_functions.yaml 里的算子声明
rg -n "^- func: linalg_lu_factor_ex" aten/src/ATen/native/native_functions.yaml
# 2. 算子实现 → 设备分发 stub
rg -n "lu_factor_stub" aten/src/ATen/native/BatchLinearAlgebra.cpp
# 3. CUDA 侧注册的实现
rg -n "REGISTER_CUDA_DISPATCH\(lu_factor_stub" aten/src/ATen/native/cuda/linalg/
# 4. 两个库的调用分别在哪
rg -n "^void lu_factor_batched_cublas|^void lu_factor_looped_cusolver" aten/src/ATen/native/cuda/linalg/
# 5. 用户开关
rg -n "linalgPreferredBackend" aten/src/ATen/Context.h
rg -n "preferred_linalg_library" torch/backends/cuda/__init__.py
```

追出来的路径：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 560}}}%%
%% 图：从 linalg_lu_factor_ex 追到两个库的调用
flowchart TB
    Y["<b>native_functions.yaml</b><br/>linalg_lu_factor_ex"] --> I["<b>native/BatchLinearAlgebra.cpp</b><br/>TORCH_IMPL_FUNC(linalg_lu_factor_ex_out) 调 lu_factor_stub"]
    I -->|"REGISTER_CUDA_DISPATCH"| L["<b>native/cuda/linalg/BatchLinearAlgebra.cpp 的 lu_factor</b><br/>按用户开关和形状选库：要改的就是这里"]
    L --> B["<b>BatchLinearAlgebraLibBlas.cpp</b><br/>lu_factor_batched_cublas"]
    L --> C["<b>BatchLinearAlgebraLib.cpp</b><br/>lu_factor_looped_cusolver"]
```

选择只发生在 `lu_factor` 这一个函数里，所以最终的 diff 只有一个文件。

再看测试：`rg -n "def test_linalg_lu" test/test_linalg.py` 找到 `test_linalg_lu_family` 和 `test_linalg_lu_solve`。它们不区分用了哪个库，只管结果对不对，正好说明这个改动不需要新测试来保证正确性。从 API 名追到实现、把测试当规格读，方法见[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)。

### 4. diff

#### 4.1 新规则：阈值随 batch 和 dtype 变

原来的条件是 `m >= 512`。新规则写成一个函数 `get_lu_factor_solver_backend(batch, m, n, dtype)`：先处理两种一定用 cuSOLVER 的情况，非方阵（cuBLAS 不支持）和 batch=1（没有批量优势）；其余按下面的式子选：

```text title="新规则"
n × n > 阈值  → cuSOLVER
n × n ≤ 阈值  → cuBLAS
```

阈值查这张表，`isqrt` 是开平方后去掉小数：

| dtype | batch = 2 | batch > 2 |
|---|---|---|
| float32、complex64 | 8400 × batch | 18600 × batch |
| float64 | 2200 × batch | 16600 × batch × isqrt(batch) |
| complex128 | 2200 × batch | 5200 × batch × isqrt(batch) |

Table: #185344 的阈值

代入 issue 里的主例：float32，batch=128，阈值是 `18600 × 128 = 2380800`，开平方得 1542。所以 n 不超过 1542 都用 cuBLAS，原来在 512 就切走了。issue 里 n=512 那次 100.1 ms 的调用，新规则会留在 cuBLAS。

issue 里还有一张实测的交叉点表，把它和新旧规则画在一起：

![float32 下新旧规则的切换点与 issue 实测的交叉区间](/img/in-post/two-real-prs-pytorch-and-vllm-crossover.svg)

**说明**：

- 旧规则只在 batch=8 附近是对的，batch 越大偏得越多。
- 新规则的切换点跟着 batch 右移，比 Ada 上实测的都早一些。阈值是用 A100、H100、L40、RTX 5090 四种卡拟合的，Ada 不在其中；描述里也写了目标是 "mostly GPU-agnostic"，不为某一种卡单独调。
- 切换点附近两个库本来就差不多快，选早一点，代价通常不大；真正要避免的是 512 那种差十倍的选择。

float64 和 complex128 为什么要多乘一个 `isqrt(batch)`？代码注释的说法是 "cuBLAS's cost grows more slowly with N for float64 than for other dtypes"。这是从数据里看出来的规律，不是推导出来的。

#### 4.2 只改有数据的平台

第二处改动在 `lu_factor` 里，把原来的条件限制到 ROCm，其余平台改用新函数：

```cpp title="lu_factor 里的 ROCm 分支与新函数调用"
+#ifdef USE_ROCM
+    // FIXME: this heuristic is likely incorrect for ROCM.
     if (m != n || (batch_size == 1 || m >= 512)) {
       lu_factor_looped_cusolver(input, pivots, infos, compute_pivots);
     } else {
       lu_factor_batched_cublas(input, pivots, infos, compute_pivots);
     }
+#else
+    const auto solver_backend = get_lu_factor_solver_backend(batch_size, m, n, input.scalar_type());
```

"+104 −0" 就是这么来的：旧逻辑一行没删。AMD 的卡上没有测过数据，就不改，留一条 `FIXME`。整个 diff 没有格式化，没有顺手重构：第一屏是注释，写明数据从哪来、规则是什么；第二屏是函数；第三屏是接线。怎样把改动收到这么小，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 5. 测试与数据

PR 的数据部分是描述里的一张验证表，标题 "LU Backend Heuristic Validation"。它拿新规则对 3792 个采样点逐个预测，再和实测最快的库比：

| 分组 | 选对的比例 |
|---|---|
| 总计 | 3696 / 3792（97.5%） |
| 按 GPU | A100 98.8%、H100 96.9%、L40 96.5%、RTX 5090 97.6% |
| 按 dtype | float32 98.3%、float64 96.4%、complex64 98.6%、complex128 96.5% |
| 按 batch | 2：95.8%<br/>4：94.4%<br/>8：97.7%<br/>16：98.9%<br/>32：98.7%<br/>64：99.5% |

Table: #185344 描述里的验证结果

选错的有 96 个，描述里逐条列出了 GPU、dtype、batch、n、选了哪个、哪个更快、慢多少倍：93 个慢不到 1.5 倍，3 个在 1.5 到 3 倍之间，没有超过 3 倍的。最差的一个可以自己代入公式验算：

![规则选错的一例：complex128、batch=64、n=1536](/img/in-post/two-real-prs-pytorch-and-vllm-misprediction.svg)

阈值对应的切换点是 n≈1631，1536 落在它左边，于是选了 cuBLAS；实测 cuSOLVER 更快，在 H100 上多花 0.81 倍时间。

这张表没有写"快了多少倍"，因为一条选择规则不能用单一加速比描述。它回答的是三个问题：测了多大范围、选对多少、选错时最多损失多少。reviewer 据此就能判断风险，不必自己跑 benchmark。作者也主动写了弱点："batch=2 is the noisy area"。另外要看清它的边界：验证表里的 batch 是 2 到 64，batch=128 这一档在描述里没有单独的命中率。

性能改动的数字怎么准备、怎么写进描述，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 6. CI

#### 6.1 跑了什么

作者在 PR 开出后 8 分钟左右自己打了五个标签（16:40–16:41）：`module: cuda`、`module: cublas`、`module: linear algebra`、`release notes: linalg_frontend` 和 `ciflow/trunk`。前四个用于分类，`ciflow/trunk` 会触发 CI：除了每个 PR 都跑的 `pull.yml`，再加跑 `trunk.yml`。用最后一个 commit 的 sha 查跑过哪些 workflow：

```bash title="用 head_sha 查 workflow 运行"
gh api "repos/pytorch/pytorch/actions/runs?head_sha=f642e3f2fbe25291ebbd71f8e6ed5b0000374652&per_page=100" \
  --jq '.workflow_runs[] | "\(.name)\t\(.event)\t\(.conclusion)\t\(.path)"'
```

```text title="最后一个 commit 的 workflow 运行结果"
pull                              pull_request  failure   .github/workflows/pull.yml
trunk                             push          success   .github/workflows/trunk.yml
Lint                              pull_request  success   .github/workflows/lint.yml
Lint                              push          success   .github/workflows/lint.yml
TSan                              push          success   .github/workflows/tsan.yml
BC Lint                           pull_request  success   .github/workflows/lint-bc.yml
Check mergeability of ghstack PR  pull_request  success   .github/workflows/check_mergeability_ghstack.yml
```

`gh pr checks 185344` 当时列出 219 项：178 通过、39 跳过、2 失败。

#### 6.2 两个失败是谁的

失败的是 `pull` 里的 `linux-docs / build-docs-cpp-false` 与 `build-docs-python-false`。Dr. CI 在 PR 顶部的评论把它们归为 "2 New Failures"，附的原因是 `[OSDC] Step script exited with code 127. This is a script/workflow error, not an infrastructure issue.`

| 线索 | 指向 |
|---|---|
| 退出码 127 是"命令找不到"，这个 PR 只改一个 `.cpp` | 很可能与改动无关 |
| 两个任务在 PR 上重跑后仍然失败 | 不是偶发 |
| 同期抽查的 3 次 main 运行里，它们都通过 | 不是"main 本来就红" |

Table: 两个 docs 失败的归因线索

所以只能说很可能无关，不能说已经证明无关。日志已经过期，没法再往下查。现在 docs 构建已经从 `pull.yml` 移到 `.github/workflows/docs-build.yml`。读日志和判断归属的方法，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

#### 6.3 它们为什么挡住了合入

`.github/merge_rules.yaml` 里每条规则写了三件事：管哪些文件、谁能批准、哪些检查必须通过。这个文件归 "Linear Algebra" 规则管：批准人是 mruberry、lezcano、IvanYashchuk，必过的检查是 `EasyCLA`、`Lint`、`pull`。

- **批准**：@IvanYashchuk 在名单里，满足。
- **检查**：`pull` 里有失败。只有被 Dr. CI 归为偶发或主干已坏的失败，合入机器人才会自动放过；这两个归为 New Failures，不放过。

于是 `@pytorchbot merge` 被拒。bot 回复里写的是 `Failing merge rule: Core Maintainers`，这是另一条管所有文件的规则，它的必过检查同样是这三项，所以也没通过。这一步在下一节的时间线里。

> [!NOTE] Java 经验参照：Jenkins 上的「这不是我的问题」
>
> 判断方法一样：先看同一个任务在主干上最近几次的结果，再看失败的 step 和退出码。
>
> 不一样的是权限。Jenkins 里你通常能点 Rebuild、能进 workspace 看现场；这里外部贡献者能看的是 `gh pr checks` 的清单、Dr. CI 的归因和日志。要带着无关的失败合入，得有写权限的人发 `@pytorchbot merge -i`。好处是谁在什么时候放过了什么，都留在 PR 页上。

### 7. review

#### 7.1 第一轮：三条意见都关于注释

05-27 20:15–20:20，PR 开出 3 小时 42 分后，@IvanYashchuk 提交了三条行内评论和一段总评。总评先肯定方向："The direction is right. The old `m >= 512` cutoff is too coarse for batched square LU"。三条行内意见没有一条关于算法：

| 意见（原文摘录） | 作者的回应 | 结果 |
|---|---|---|
| 注释写约 3200 个点，描述写约 3800，表里合计 3792："Can we make these numbers agree…the provenance needs to be easy to trust later." | "New data came in, need to update." | 改成 `about 3800 points` |
| 注释里有 "test on Blackwell"："What Blackwell? The PR description says 5090 was used, it's also Blackwell." | 解释 5090 面向推理，fp64 要看模拟功能；@johannesz-codes 插话纠正 CUDA 版本，作者接受，并记下要补测 | 四天后补测，注释改成验证结论 |
| 注释里的 `// Authored with Claude.`："does not help explain or maintain the heuristic. It's your code still." | "Will remove it. All the dirty work is done by me :)" | 删掉 |

Table: #185344 第一轮的三条行内意见

这三条守的是同一件事：以后维护这段代码的人，能不能只靠注释弄清阈值从哪来。

关于 Claude 那句：reviewer 没有说不能用 AI，说的是这句话放在源码里没有维护价值。描述末尾的 "Authored with Claude." 保留了下来，进了 commit message。按现在的 `AI_POLICY.md` 和 PR 模板，AI 写的内容要放进描述里单独标明的一节（"Agent details"），Summary 只许人写。

#### 7.2 讨论后没有做的一项

总评里还有一个更大的建议：给用户加一个显式选 cuBLAS 的开关。作者回复："I am not sure that having cublas as a separate backend is justifiable just yet -- LU, QR, LU_solve, LSTSQ -- the benchmarks are old there, they need a re-eval"。意思是把 cuBLAS 做成正式选项，要先把相关算子都重测一遍，不该塞进这个 PR。reviewer 没有坚持。这是一次合格的拒绝：说清了代价，也说清了什么条件下才该做。

#### 7.3 补测、批准、合入

05-31 19:32，作者补上验证结果："OK, no need to modify things when testing cusolver/cublas on CUDA 13.2 each with/without fp64 emulation enabled." 随后推了三个 commit，19:41 点名请 reviewer 再看一遍："could you give it another review pass?"

06-01 晚上的二十分钟：

| 时间 | 谁 | 做了什么 |
|---|---|---|
| 22:04 | @IvanYashchuk | 批准，22:05 评论 `@pytorchbot merge` |
| 22:08 | bot | Merge started，预计 0–4 小时 |
| 22:13 | bot | Merge failed：`pull / linux-docs / build-docs-cpp-false` 未通过 |
| 22:20 | @nikitaved | `@pytorchbot merge -i` |
| 22:22 | bot | 忽略那 2 项检查，继续合入 |
| 22:23 | bot | 推到 main，打 `Merged`，关闭 PR |

Table: #185344 从批准到合入

合入规则和 `-i` 的限制，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

#### 7.4 怎样看出 review 到底改了什么

这个 PR 页上有 8 个 commit，标题全是 "Update"，正文只有 `[ghstack-poisoned]`。ghstack 把一叠互相依赖的改动各开一个 PR，每次重推都留一条这样的记录，逐个点开看不出思路。要比较第一个和最后一个 commit：

```bash title="比较第一个和最后一个 commit"
gh api repos/pytorch/pytorch/compare/ccaaba92...f642e3f2 --jq '.files[] | select(.filename|endswith("cuda/linalg/BatchLinearAlgebra.cpp")) | .patch'
```

剔除 rebase 从 main 带进来的变化，真正因为 review 改的是上面表里那三处，外加一个注释里的全角破折号换成 `-`。阈值常数一个没变。ghstack 怎么用，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

> [!NOTE] Java 经验参照：feature branch 加 squash
>
> GitHub 上的 Java 项目大多一个 feature branch 一个 PR，读 PR 时逐个 commit 看思路。ghstack 的 PR 不能这样读，要看首尾两个 commit 的差异。
>
> 另一处不同在合入之后：这里主干上的 commit 由机器人生成，正文带着描述全文和 `Pull Request resolved:` 链接，读历史时不必再翻回 PR 页。

### 8. 合入之后

#### 8.1 进了哪个版本

合入 commit 是 main 上的 `230db5d50ab7`，message 是描述全文加两行：`Pull Request resolved: …/pull/185344` 和 `Approved by: …/IvanYashchuk`。查它进了哪个版本：

```bash title="查 PR #185344 进了哪个版本"
# 在 pytorch 完整克隆里执行；浅克隆列不全，改用第二条
git tag --contains 230db5d50ab7181876abd9a5ac5c4aca70c7d79b | grep -E '^v2\.' | sort -V | head -1
gh api repos/pytorch/pytorch/compare/v2.13.0...230db5d50ab7181876abd9a5ac5c4aca70c7d79b --jq '{status, behind_by}'
```

第一条得到 `v2.13.0-rc1`；第二条返回 `status: behind, behind_by: 567`，说明 v2.13.0 已经包含它。v2.13.0 于 07-09 发布，离合入 37 天，离 issue 开出 69 天。从 commit 找回当时的讨论、查一个修复进了哪个版本，见[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)。

#### 8.2 后来又变成了什么

没有 revert。到 v2.14.0 为止，这个函数和合入时一样。同一位作者之后继续做了两件事：

- **#190329**（09-09 合入）：自己写了一个批量 LU kernel。它的描述说，弃用 MAGMA 时卡在了 LU 上，cuSOLVER / cuBLAS 这一对比不过 MAGMA。
- **#190661、#195439**（09-16、10-09 合入）：CUDA 上的 LU 不再使用 MAGMA。

所以 v2.16.0 里的 `get_lu_factor_solver_backend` 多了第三个返回值 `CUSTOM`，而且最先判断：

| 输入（要选主元的 LU，v2.16.0） | 用什么 |
|---|---|
| 方阵，batch ≥ 4，n ≥ 256 | 自定义 kernel（`LinAlgBlas3Kernels.cu`） |
| 非方阵，batch ≥ 4，m ≤ 1024 | 自定义 kernel |
| 其余非方阵、batch = 1 | cuSOLVER |
| 其余方阵 | #185344 的阈值，cuBLAS 或 cuSOLVER |

Table: v2.16.0 里 LU 分解选哪个实现

issue 的主例 batch=128、n=512 现在走自定义 kernel。#185344 的常数一个没改，但只管剩下的小批量和小矩阵了；作者留的 ROCm `FIXME` 也还在。合入不是终点：一条拟合出来的规则，会被更快的实现接管，而当初那句注释（测了哪些卡、多少个点）正是后来的人判断能不能动它的依据。

## 四、走读二：vLLM #47272

### 1. 先认识几个名字

- **KV cache 与块**：模型生成时要保存每个 token 的 key 和 value，叫 KV cache。vLLM 把这片显存切成等大的块，一块装固定个数的 token（下面的例子里是 16 个）。请求变长，就再领一块。
- **`max_model_len`**：一个请求最长能有多少 token，提示和生成的合在一起算。
- **null block**：管理这些块的 `BlockPool` 在启动时永久留下 0 号块当占位符，不分给任何请求。所以总共 N 块，能用的只有 N − 1 块。
- **抢占（preemption）**：显存不够时，调度器挑一个请求，收回它的块，把它放回等待队列，等有空位再从头算。正常情况下，它让出的块能让别人先跑完。
- **auto-fit**：用户把 `max_model_len` 设成 `-1`，vLLM 就按现有显存自动算一个能支持的最大长度。

### 2. 起点

#### 2.1 症状：能启动，请求却永远跑不完

这个 PR 修的是一个边界：总块数刚好等于一个最长请求需要的块数。PR 描述里的例子，50 块，每块 16 个 token，`max_model_len=800`：

![50 块里只有 49 块能用，800 个 token 的请求差一块](/img/in-post/two-real-prs-pytorch-and-vllm-null-block.svg)

启动检查拿 800 需要的 50 块和**总块数** 50 比，通过了，日志还会打出 `Maximum concurrency for 800 tokens per request: 1.00x`。真正运行时只有 49 块能用。一个 770 个 token 的提示进来，再生成 40 个：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
%% 图：差一块时，请求怎样陷入循环
flowchart TB
    A["<b>进入运行</b><br/>提示 770 个 token，49 块放得下"] --> B["<b>逐个生成</b><br/>总长超过 784，需要第 50 块"]
    B --> C["<b>分配失败</b><br/>allocate_slots() 返回 None"]
    C --> D["<b>被抢占</b><br/>• 没有别的请求可以让位，只能抢占自己<br/>• 已算的 token 数清零，块全部收回"]
    D --> E["<b>放回等待队列</b><br/>重新排队，仍然需要 50 块"]
    E -->|"再试一次，结果一样"| C
```

正常的抢占会让某个请求先跑完，这里没有别人可让，于是每一步都原样重试，速度永远是 0 tok/s，也不报错。

#### 2.2 历史：部分修复过一次，issue 还被自动关闭

| 时间 | 事件 |
|---|---|
| 02-28 | @kvcache670 开 issue #35541 "vLLM hangs indefinitely with low `num_gpu_blocks_override`"，同日自己开了修复 PR #35542（未合入） |
| 03-31 | @vnnm404 补充：提示加长一倍就能稳定复现 |
| 04-29 | maintainer @njhill 的 #41069 合入，启动检查开始考虑 `num_gpu_blocks_override`，但按**总块数**检查 |
| 06-29 | issue 90 天没有动静，被标 stale |
| 07-01 | #47272 开出 |
| 07-30 | issue #35541 因为没人说话被 stale bot 自动关闭，这时 #47272 已经开了一个月 |

Table: issue #35541 的前史

PR 描述第一句就交代了这段历史："Fixes #35541 (still not fully resolved)"，接着说明 #41069 按总块数检查，刚好相等的情况仍然会挂死；而且只覆盖了 override 这一条路，没有覆盖按显存算出的块数。

描述里还有单独一段 "Not a duplicate"，写明和 #41069、#35542 各差在哪。这是 vLLM 对 AI 辅助 PR 的要求：描述必须说明为什么不重复，并声明用了 AI。作者在末尾写了 "AI assistance (Claude Code) was used to investigate and draft this change; all changed lines were reviewed and the tests were run locally"，自己的三个 commit 都带 `Co-authored-by: Claude` 和 `Signed-off-by`。动手前怎样查重，见[《找到切入点》](/finding-your-entry-point-in-open-source.html)；签名和 AI 声明怎么写，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

> [!NOTE] 这几条规则现在写在哪
>
> 当时查重命令和描述要求在 `AGENTS.md`，v0.35.0 里移到了 `docs/contributing/agent-workflow.md`，内容还在。PR 模板当时是 Purpose / Test Plan / Test Result，现在是 Motivation / Modifications / Result，外加一个可选的 Details。

### 3. 阅读

从现象到代码，作者需要找到四个位置：

1. 那条 "Maximum concurrency" 日志在哪打的
2. 启动检查是哪个函数，它拿的块数从哪来
3. null block 在哪保留
4. `num_gpu_blocks_override` 在哪定义

v0.28.0 不含这个 PR，正好用来看修改前的样子：

```bash title="从 Maximum concurrency 日志追到启动检查"
# 在 vllm v0.28.0 根目录执行
rg -n "Maximum concurrency for" vllm/                       # → vllm/v1/core/kv_cache_utils.py
rg -n "def get_kv_cache_configs|def _check_enough_kv_cache_memory|def check_enough_kv_cache_memory|def _auto_fit_max_model_len|def estimate_max_model_len" vllm/v1/core/kv_cache_utils.py
rg -n "null_block" vllm/v1/core/block_pool.py               # → BlockPool.__init__ 里取出一块并标 is_null
rg -n "def get_usage" vllm/v1/core/block_pool.py            # → 已经在减 1，说明"可用 = 总数 − 1"是既定事实
rg -n "num_gpu_blocks_override" vllm/config/cache.py
rg -ln "num_gpu_blocks_override=3[23]" tests/               # → 哪些测试把池子开得刚好够一个请求
```

第一条命令用的是日志里的字符串，不需要先懂调度器。用日志或报错的原文反查源码，见[《读懂一个百万行的代码库》](/reading-a-million-line-codebase.html)。

最关键的发现在 `get_kv_cache_configs`：不管块数是用户用 `num_gpu_blocks_override` 指定的、用 `kv_cache_memory_bytes` 指定的，还是按显存算出来的，最后都汇进同一个变量 `available_memory`，检查和 auto-fit 都从它出发。作者在描述里写："this covers `num_gpu_blocks_override`, `kv_cache_memory_bytes`, and profiled memory with one change"。

最后一条命令找到三个文件，其中 `test_async_scheduling.py` 和 `test_logprobs.py` 用 32 块配 `max_model_len=512`，正好踩在新边界上。这两个文件后来成了 CI 失败的来源。

### 4. diff

#### 4.1 检查时少算一块，分配时不变

核心改动在 `get_kv_cache_configs`：

```python title="get_kv_cache_configs 里预留 null block"
+    # Reserve the null block BlockPool permanently holds back, so auto-fit and
+    # the capacity check both plan against usable blocks. Allocation below
+    # still uses the full memory.
+    check_memory = [
+        avail_mem - _pool_bytes_per_block(vllm_config, groups) if groups else avail_mem
+        for groups, avail_mem in zip(projected_groups_per_worker, available_memory)
+    ]
```

然后把 auto-fit 和启动检查的参数从 `available_memory` 换成 `check_memory`。分配那一步仍用 `available_memory`：

![同一份显存，两个用途：分配用全部，检查用减掉一块之后的](/img/in-post/two-real-prs-pytorch-and-vllm-check-memory.svg)

为什么分配不能也减掉一块？null block 自己也占一块显存，分配时必须算上它。改完之后，上面的例子在启动时就退出：`ValueError: ... max seq len (800) ... estimated maximum model length is 784`。784 就是 49 × 16。

这是最小的改法：不改 `BlockPool`，不改调度器，报错复用原有的那一条。

#### 4.2 另一个入口做同样的减法

公开函数 `check_enough_kv_cache_memory` 当时只被测试使用，也做了同样的减法：

```python title="check_enough_kv_cache_memory 里的同样减法"
+        groups = get_kv_cache_groups(vllm_config, dict(kv_cache_spec))
+        check_memory = (
+            available_memory - _pool_bytes_per_block(vllm_config, groups)
+            if groups
+            else available_memory
+        )
```

`dict(kv_cache_spec)` 复制一份，是因为分组时可能就地改动它。这一处由 maintainer @njhill 在批准前自己推上来。

#### 4.3 其余五个文件都是测试

| 文件 | 改了什么 |
|---|---|
| `tests/v1/core/test_kv_cache_utils.py` | 加三个用例；一个已有用例的显存加一块 |
| `tests/v1/e2e/general/test_async_scheduling.py`<br/>`tests/v1/sample/test_logprobs.py` | `num_gpu_blocks_override` 从 32 改成 33 |
| `tests/v1/e2e/general/test_context_length.py` | KV cache 从 1 MB 改成 2 MB |
| `tests/v1/engine/test_init_error_messaging.py` | `dtype="float16"` 改成 `torch.float16`，@njhill 顺手修的类型 |

Table: #47272 改动的五个测试文件

> [!NOTE] 这段代码现在在哪
>
> v0.35.0 里，规划 KV cache 的函数已经移到 `vllm/v1/core/kv_cache_planning.py`（#61183），块大小改由 builder 计算（#53558），所以那一行变成了 `_pool_bytes_per_block_from_builder(builder, …)`。注释和减一块的逻辑原样保留。公开函数 `check_enough_kv_cache_memory` 和它的用例已经删除，另外两个用例在 `tests/v1/core/test_kv_cache_planning.py`。"Maximum concurrency" 那条日志还在 `kv_cache_utils.py`。

### 5. 测试与数据

新增的三个测试都不需要 GPU，每个 docstring 都写了为什么要这样断言：

| 测试 | 给它多少块 | 期望 |
|---|---|---|
| `test_kv_cache_reserves_null_block_for_max_model_len` | 512 个 token 要 32 块，刚好给 32 块；override 和按显存两条路各测一遍 | 抛 `ValueError`，信息含 "max seq len" |
| `test_auto_fit_max_model_len_reserves_null_block` | `max_model_len=-1`，刚好给 64 块 | auto-fit 定在 `63 * 16`，不是 `64 * 16` |
| `test_check_enough_kv_cache_memory_reserves_null_block` | 32 块、33 块 | 前者拒绝，后者接受 |

Table: #47272 新增的三个测试

三个测试都踩在边界上：少一块就挂，多一块就过。这样的测试在修复前必然失败，修复后必然通过。

端到端的验证没有另写测试，而是放在描述里：一段十几行的复现脚本（`facebook/opt-125m`、`load_format="dummy"`、50 块、`max_model_len=800`），加上前后对比 "before: hangs at 0 tok/s; after: raises at startup"。脚本不用下载权重，reviewer 复制就能跑。测试计划只有一条命令：`pytest tests/v1/core/test_kv_cache_utils.py -k reserves_null_block`。没有 benchmark，因为这个修复不涉及性能。测试和复现脚本怎么写，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 6. CI

#### 6.1 前 50 天几乎没有跑

PR 开出后，bot 的第一条评论就说明了："PRs do not trigger a full CI run by default." 从记录看，7 月 1 日到 8 月 19 日只跑过 `pre-commit`、DCO 和 mergify 的检查。08-20 06:44 @njhill 打上 `ready` 标签，06:45 评论 `/ci run`，触发 Buildkite #84702。

#### 6.2 六个失败，三个原因，都是自己引入的

三个测试各在两种硬件上失败，所以是六个任务。作者 09:11 的评论给出了根因：

> "three existing tests configure the KV cache pool at exactly the boundary the startup check now rejects. Their requests stay far below `max_model_len`, which is why the pre-existing hang never surfaced in them."

| 测试 | 原来的配置 | 为什么以前能过 | 怎么改 |
|---|---|---|---|
| `test_async_scheduling.py` | 32 块，`max_model_len=512` | 最长的请求只有 67 个 token，从没碰到边界 | 33 块，意图不变 |
| `test_logprobs.py` | 同上 | 最长的请求 77 个 token | 33 块 |
| `test_context_length.py` | KV cache 1 MB，一块 589824 字节，只够一块 | auto-fit 算出 16 个 token，而能用的块是 0；唯一的请求本来就要被拒绝 | 2 MB，三块，两块可用 |

Table: 三个失败的测试与修法

作者还做了两件让 reviewer 省事的事：写明查过整个 `tests/`，只有这三处踩在边界上；在 CPU 构建上逐个确认旧配置能复现 CI 的报错，新配置能通过。

#### 6.3 第二次全绿

修复推上去、合并 main 之后，09:38 作者和 @njhill 几乎同时发了 `/ci run`，Buildkite #84725 跑了 1 小时 10 分。`gh pr checks 47272` 当时列出 88 项，全部通过。

任务名可以对回 `.buildkite/test_areas/` 里的配置。每个任务都写着自己依赖哪些源码路径，改到了才跑（下表是 PR 当时的名字）：

| Buildkite 任务名（`gh pr checks`） | 配置文件与 label | `source_file_dependencies` 命中 |
|---|---|---|
| `nvidia-h200-v1-core-plus-kv-plus-metrics` | `misc.yaml` "V1 Core + KV + Metrics" | `vllm/v1/`、`tests/v1/core` |
| `nvidia-h200-e2e-core`、`amd-mi250-e2e-core` | `engine.yaml` "e2e Core (1 GPU)" | `vllm/v1/`、`tests/v1/e2e/general/` |
| `nvidia-h200-e2e-scheduling`、`amd-mi250-e2e-scheduling` | `engine.yaml` "e2e Scheduling (1 GPU)" | 同上 |
| `nvidia-h200-v1-sample-plus-logits`、`amd-mi300-v1-sample-plus-logits` | `misc.yaml` "V1 Sample + Logits" | `vllm/v1/`、`tests/v1/sample` |

Table: Buildkite 任务名对回 test_areas

配置里的 `mirror: amd` 表示同一个任务再到 AMD 卡上跑一遍，失败因此成对出现。v0.35.0 里这几个任务改名为 V1 Core、V1 Sample、E2E Core、E2E Scheduling。改动怎样决定跑哪些任务、`/ci run` 谁能发、红了怎样判断归属，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 7. review

#### 7.1 社区成员：先划清边界

08-16 20:02 与 22:17，@malaiwah（不是 maintainer）留了两条长评论。第一条是在一张 RTX 5090 上的实测：混合 Mamba 模型，只改 `--gpu-memory-utilization`，六行结果。其中两行：

| `--gpu-memory-utilization` | 结果 | 归谁修 |
|---:|---|---|
| 0.9555 | 启动成功，然后一直 0 tok/s | 正是这个 PR 的边界 |
| 0.9585 | 启动成功，然后反复重算提示，一个 token 也不输出 | 这个 PR 修不了 |

Table: @malaiwah 实测里的两行

这也说明按显存自动算块数时真的会碰上这个边界。第二条评论说他为后一种情况另开了 #52530，并写明："**This PR owns the capacity side.** … **Please do not merge #52530 instead of this.**" 发现相邻问题的人主动划清边界，没有开一个覆盖两者的竞争 PR。

#### 7.2 maintainer：一条带代码的意见

08-18 05:34，PR 开出 47 天 13 小时后，@njhill 留下唯一一条 maintainer 行内评论：

> "The auto-fit path skips the reservation, so the boundary case survives when `max_model_len=-1`"

作者原来的版本只在启动检查里减了一块，auto-fit 仍然按全部块数算，会选出一个要用满所有块的长度。@njhill 给出了替代代码，把减法提到 auto-fit 之前，并要求补第三个测试。上一节那段 `check_memory` 就是他的建议。

13:15 作者回复："Applied as suggested"，附上端到端的验证：50 块、`max_model_len=-1`，以前 auto-fit 选 800 然后挂死，现在选 784，请求能跑完。

#### 7.3 讨论后没有做的一项

@malaiwah 提出可以把请求那一侧的修复也并进来。作者回复："I'd like to keep this PR's scope small — the startup capacity fix only."

#### 7.4 maintainer 自己补上最后一点

08-20 06:43–06:46，@njhill 推了一个 commit（就是上面第二个入口的减法和它的测试），合并 main，打 `ready`，批准，发 `/ci run`，并打开 auto-merge：CI 一绿就自动合入。maintainer 能直接往贡献者的分支推 commit，是因为开 PR 时保留了"允许 maintainer 编辑"这个选项。

另外，`claude[bot]` 在 07-01 留了一条："automated review is disabled"。vLLM 的 AI review 对 fork 来的 PR 默认关闭，要 maintainer 评论 `@claude review` 才跑一次。怎样回应 review、什么时候坚持，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 8. 合入之后

#### 8.1 没赶上 v0.28.0

08-20 10:49，CI 结束后自动合入，commit 是 `76fb6d210a57`。六天后 v0.28.0 发布，它**不在**里面：

```bash title="查 PR #47272 进了哪个版本"
# 在 vllm 完整克隆里执行
git fetch --tags origin
git merge-base --is-ancestor 76fb6d210a57c7efbb61fa6cb029d1fa1911bfb5 v0.28.0; echo $?   # 1：不在
git merge-base --is-ancestor 76fb6d210a57c7efbb61fa6cb029d1fa1911bfb5 v0.29.0; echo $?   # 0：在
git merge-base v0.28.0 origin/main                                                       # 53e211d292…，08-17 的 #52570
```

| 时间 | 事件 |
|---|---|
| 08-17 13:19 | #52570 合入 main，`releases/v0.28.0` 分支以它为基点 |
| 08-20 10:49 | #47272 合入 main |
| 08-20 → 08-25 | release 分支又收了 13 个 commit：11 个从 main 挑过来，一个 revert，一个调整 release CI 的超时；没有 #47272 |
| 08-26 17:46 | v0.28.0 发布 |
| 09-09 16:54 | v0.29.0 发布，包含 #47272，离合入 20 天 |

Table: #47272 与两次发布

vLLM 的文档写 release 分支在发布前 1–2 天切出，这一次基点比发布早了 9 天。只读文档推不出一个改动在不在某一版，要用 tag 和 `merge-base` 核对。切分支之后哪些修复还能进去，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

#### 8.2 相邻的两个 PR，一正一反

```bash title="查提到 #47272 的 PR"
gh pr list --repo vllm-project/vllm --state all --search "47272 in:body,title" \
  --json number,title,state,createdAt
```

- **#52530**（@malaiwah，请求侧）：08-21 主动关闭，留言 "Closing in favor of the maintainer-requested path"。
- **#48724**（@ricky-chaoju，07-15 开出）：专修 auto-fit 那条路，描述里写 "This is not a duplicate of #47272"。这句话 7 月 15 日是对的；8 月 18 日 #47272 在 review 中把 auto-fit 也收了进来，它就重复了。它一直开到 09-24 才关闭，作者留言 "Duplicate of #47272"。
- 另有 #51156，只是提到了这个编号。

没有 revert。#48724 说明查重不是一次性的动作：PR 开着的时候，别人的 PR 也在变。查重的命令见[《找到切入点》](/finding-your-entry-point-in-open-source.html)。

## 五、核心问题：时间去了哪里

### 1. PyTorch #185344 的时间线

时间戳来自 `gh issue view`、`gh api .../issues/N/events`、`/pulls/N/comments`、`/pulls/N/commits` 与 `/issues/N/comments`：

| 时间 | 事件 | 用时 | 归类 |
|---|---|---|---|
| 04-30 16:21 → 05-27 16:33 | issue 开出到 PR 开出；PR 带着 3792 个点的数据，推断这段主要在采数据 | 27 天 | GitHub 上看不见 |
| 05-27 16:33 → 16:58 | 开 PR、请求 4 位 reviewer、打标签、推两个 commit、改标题 | 25 分钟 | 作者工作 |
| 05-27 16:58 → 20:15 | 等首轮 review | 3 小时 17 分 | 等 review |
| 05-27 20:15 → 21:03 | 三条意见逐条回复，推两个 commit | 48 分钟 | 往返 |
| 05-27 21:03 → 05-31 19:32 | 补测 CUDA 13.2 上开、关 fp64 模拟的情况 | 3 天 22 小时 | 作者工作（意见引出的补测；中间没有记录） |
| 05-31 19:32 → 20:01 | 写结论、推三个 commit、点名请 reviewer 再看 | 29 分钟 | 往返 |
| 05-31 20:01 → 06-01 22:04 | 等二次 review | 1 天 2 小时 | 等 review |
| 06-01 22:04 → 22:23 | 批准，merge 失败，`merge -i`，合入 | 19 分钟 | CI 与合入 |

Table: PyTorch #185344 的时间线

PR 开着的 5 天 6 小时里：作者工作约 4 天，等 review 约 1 天 5 小时，往返约 1 小时 17 分，处理 CI 和合入 19 分钟。

```mermaid
%%{init: {"gantt": {"useWidth": 835, "fontSize": 15, "sectionFontSize": 15, "barHeight": 24, "barGap": 6, "leftPadding": 90, "rightPadding": 20}}}%%
%% 图：PyTorch #185344 PR 阶段的时间分布（北京时间，按归类分行）
gantt
    todayMarker off
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %m-%d
    tickInterval 1day
    section 作者工作
    开 PR、打标签、两个 Update        :p1, 2026-05-27 16:33, 2026-05-27 16:58
    补测 CUDA 13.2 的 fp64 模拟       :p3, 2026-05-27 21:03, 2026-05-31 19:32
    section 等 review
    首轮 review                      :crit, w1, 2026-05-27 16:58, 2026-05-27 20:15
    二次 review                      :crit, w2, 2026-05-31 20:01, 2026-06-01 22:04
    section 往返
    逐条回复意见                      :r1, 2026-05-27 20:15, 2026-05-27 21:03
    补测结论并点名                    :r2, 2026-05-31 19:32, 2026-05-31 20:01
    section CI 与合入
    merge 失败到 merge -i 合入        :c1, 2026-06-01 22:04, 2026-06-01 22:23
```

- **正常成本**：数据。没有那 3792 个点，就没有验证表，reviewer 只能自己跑一遍才敢批准；issue 也早就写明要测什么。四天的补测由一条评论引出，换来的是阈值不用改的把握。
- **可以省的**：几乎没有。三条行内意见，提交前自己拿描述核对一遍注释就能避免，但它们一共只花了不到一小时。

### 2. vLLM #47272 的时间线

| 时间 | 事件 | 用时 | 归类 |
|---|---|---|---|
| 02-28 03:45 → 04-29 06:44 | issue 开出，到 #41069 合入（部分修复） | 60 天 | 别人的工作 |
| 04-29 06:44 → 07-01 16:51 | 部分修复之后，到 #47272 开出 | 63 天 | GitHub 上看不见 |
| 07-01 16:51 → 18:08 | 以 draft 开出，两次 force-push，转为 ready；2 秒内按 CODEOWNERS 自动请求 9 位 reviewer | 77 分钟 | 作者工作 |
| 07-01 18:08 → 07-12 15:02 | 没有人 review | 10 天 21 小时 | 等 review |
| 07-12 15:02 → 07-21 19:00 | mergify 打 `needs-rebase`，到作者解决冲突、标签移除 | 9 天 4 小时 | 等作者 rebase |
| 07-21 19:00 → 08-18 05:34 | 没有 maintainer 回应；08-16 有社区成员两条评论 | 27 天 11 小时 | 等 review |
| 08-18 05:34 → 13:15 | 作者改 auto-fit、加测试、force-push、回复两人 | 7 小时 41 分 | 作者工作与往返 |
| 08-18 13:15 → 08-20 06:43 | 等 maintainer 下一步 | 1 天 17 小时 | 等 review |
| 08-20 06:43 → 06:46 | maintainer 推 commit、合并 main、打 `ready`、批准、`/ci run`、开 auto-merge | 3 分钟 | 往返 |
| 08-20 06:46 → 08:33 | Buildkite #84702，6 项失败；作者没等跑完就开始修 | 1 小时 47 分 | CI |
| 08-20 08:33 → 09:11 | 修三个测试，逐个解释失败 | 38 分钟 | 作者工作 |
| 08-20 09:11 → 09:38 | 合并 main，再次 `/ci run` | 27 分钟 | 往返 |
| 08-20 09:38 → 10:49 | Buildkite #84725 全绿，自动合入 | 1 小时 11 分 | CI |

Table: vLLM #47272 的时间线

PR 开着的 49 天 18 小时里：等 review 约 40 天，等作者 rebase 约 9 天，作者工作与往返约 10 小时，CI 约 3 小时。

```mermaid
%%{init: {"gantt": {"useWidth": 835, "fontSize": 15, "sectionFontSize": 15, "barHeight": 24, "barGap": 6, "leftPadding": 90, "rightPadding": 20}}}%%
%% 图：vLLM #47272 PR 阶段的时间分布（北京时间，按归类分行）
gantt
    todayMarker off
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %m-%d
    tickInterval 1week
    section 作者工作
    开 PR、两次 force-push           :a1, 2026-07-01 16:51, 2026-07-01 18:08
    补 auto-fit 与第三个测试          :a3, 2026-08-18 05:34, 2026-08-18 13:15
    修 3 个测试并解释失败             :a4, 2026-08-20 08:33, 2026-08-20 09:11
    section 等作者
    有冲突，等 rebase                :active, a2, 2026-07-12 15:02, 2026-07-21 19:00
    section 等 review
    没有人 review                    :crit, w1, 2026-07-01 18:08, 2026-07-12 15:02
    没有 maintainer 回应             :crit, w2, 2026-07-21 19:00, 2026-08-18 05:34
    等 maintainer 下一步             :crit, w3, 2026-08-18 13:15, 2026-08-20 06:43
    section 往返
    推 commit、ready、/ci run        :r1, 2026-08-20 06:43, 2026-08-20 06:46
    合并 main、再次 /ci run           :r2, 2026-08-20 09:11, 2026-08-20 09:38
    section CI
    Buildkite 84702 报 6 项失败       :c1, 2026-08-20 06:46, 2026-08-20 08:33
    Buildkite 84725 全绿后合入        :c2, 2026-08-20 09:38, 2026-08-20 10:49
    section 外部事件
    issue 被 stale bot 关闭           :milestone, e2, 2026-07-30 10:16, 0m
    社区成员两条长评论                :milestone, e3, 2026-08-16 20:02, 0m
```

**可以省的**有三处：

1. **没有点名问过人**。47 天里作者没有在 PR 上 ping 过任何人，而贡献指南写着 "If the PR is not reviewed within 7 days, please feel free to ping the reviewer or the vLLM team"。9 位 reviewer 是按改动路径自动请求的，名单越长，越没有人觉得是自己的事，所以更要点名问一位最近改过这个文件的人。ping 了会快多少没法知道，但主动权在自己手里。
2. **冲突放了 9 天**。带着 `needs-rebase` 的 PR，reviewer 没有理由先看。
3. **一轮 CI**。提交前跑一遍 `rg -ln "num_gpu_blocks_override=3[23]" tests/`，就能找到两个踩在边界上的测试；第三个（1 MB）不容易预见。

**正常成本**：完整 CI 要等 maintainer 放行，因为 GPU 预算有限；两轮 Buildkite 各一个多小时；一条意见把范围扩大到 auto-fit，是正确的技术判断；没赶上 v0.28.0，是发布节奏决定的。等多久该 ping、冲突怎么处理，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 3. 两张时间线并排

| 指标 | PyTorch #185344 | vLLM #47272 |
|---|---|---|
| issue → PR 开出 | 27 天 | 124 天（其中 60 天是别人的部分修复） |
| PR 开着的时间 | 5 天 6 小时 | 49 天 18 小时 |
| 等 review | 约 1 天 5 小时，两段 | 约 40 天，三段 |
| 等作者 rebase | 无 | 约 9 天 |
| 作者工作与往返 | 约 4 天（几乎都是补测） | 约 10 小时 |
| CI | 19 分钟（处理失败；不算 workflow 运行时间） | 约 3 小时（两轮 Buildkite） |
| 首条 maintainer 意见 | 3 小时 42 分 | 47 天 13 小时 |
| 合入 → 正式版本 | 37 天 | 20 天 |

Table: 两张时间线并排

**两个小 PR 的时间都不在写代码上**：PyTorch 那个在数据和验证，vLLM 那个在等待。两个项目都写了 review 的预期：PyTorch 说等 reviewer 超过一周可以留言提醒，vLLM 说 2–3 天给一次状态、7 天没人看可以 ping。这两个 PR 一个远快于它，一个远慢于它，所以预期只能当作"什么时候该开口问"的依据。

### 4. GitHub 上看不见的时间

上面的归类有一条硬边界：`gh` 能取到的只有留下痕迹的东西，而两个 PR 里最长的几段都在痕迹之外。

| 阶段 | GitHub 上留下的痕迹 | 走读能算出什么 | 只有自己记得的 |
|---|---|---|---|
| 起点 | issue 创建时间、`Fixes #`、前置 PR | issue 到 PR 开出隔了多久 | 这段里到底在做什么：#185344 的 27 天只能推断为采数据，#47272 的 63 天连推断都做不了 |
| 阅读 | PR 最终改了哪些文件 | 改动落在哪一层 | 读过但没改的文件、走错的路、有意避开的更大改法 |
| diff | 每个 commit 的时间与内容 | 推送的节奏 | force-push 覆盖掉的那几版：#47272 首日两次、07-21 和 08-18 各一次，只剩事件，旧内容看不到了 |
| 测试与数据 | 新增的测试文件、描述里的数字表 | 测试放在哪、数字长什么样 | 采那 3792 个点花掉的机时、失败的拟合、没进 PR 的实验 |
| CI | 每次运行的编号、起止时间、失败项 | 跑了多久、失败归谁 | 提交前在本地跑过哪些测试、有没有搜过边界用例 |
| review | 评论与 commit 的时间戳、标签事件 | 等 review 与往返各占多少 | 第 8 天有没有想起该 ping 却没发、哪条意见自己其实不同意 |
| 合入之后 | 合入时间、`git tag --contains` 的结果 | 合入到发布隔了多久 | 有没有回访这个改动、有没有在等可能的 revert |

Table: 七个阶段的可见痕迹与不可见部分

**说明**：

1. **走读算得出来的是谁在等谁，算不出来的是作者在干什么。** 只看 #185344 的 PR 时间线，会觉得"五天就合了，很顺"，看不到前面 27 天的准备。
2. **force-push 会抹掉旧内容。** 时间线上只剩一条事件。所以回应 review 时最好追加 commit，不要 force-push；真要用，自己记下改过几版、每版改了什么。
3. **最后一列过期得非常快。** 几周之后，作者自己也说不清提交前跑过哪些测试、哪条意见当时为什么没争。所以复盘要在合入当天写。

## 六、新人能照做哪些

### 1. 逐环节对照

"能照做吗"一列按没有写权限的外部贡献者回答，依据是 PyTorch v2.16.0、vLLM v0.35.0 的规则文件和 pytorchbot 的源码（2026-12-30 查询）。

| 环节 | PyTorch #185344 | vLLM #47272 | 新人能照做吗 |
|---|---|---|---|
| issue 来源 | maintainer 开的性能 issue，附复现与实测表，没有 `actionable` | 用户的 bug 报告，部分修复过一次，后来被 stale bot 关闭 | vLLM 的可以。PyTorch 的不行：先请 maintainer 打 `actionable`，或在描述里写 `Supported by @…` |
| 关联方式 | 描述写 `Fixes …/issues/181999`；合入 commit 带 `Pull Request resolved:` 与 `Approved by:` | 描述写 `Fixes #35541 (still not fully resolved)`；合入 commit 标题带 `(#47272)` | 可以。没有完全修好时要写明还剩什么 |
| 标题 | 没有前缀，一句话 | `[Bugfix][Core]` | 可以。vLLM 的标题必须以方括号标签开头 |
| 描述结构 | 数据表，没有按模板写 | 问题、原因、复现、修法、测试，加一段 "Not a duplicate" | 可以，但要按现在的新模板写 |
| 标签 | 作者自己打三个 `module:`、`release notes:`、`ciflow/trunk`；bot 打 `open source` | mergify 按标题和路径打 `bug`、`v1`、`kv-cache-manager`；maintainer 打 `ready` | PyTorch 的可以评论 `@pytorchbot label …` 请 bot 打；vLLM 的等 bot 和 maintainer |
| commit 与签名 | ghstack 的 8 个 "Update"；EasyCLA 检查 CLA | 4 个有标题的 commit 加 2 个合并 main；都带 `Signed-off-by`，作者的 3 个带 `Co-authored-by: Claude` | vLLM 的可以。ghstack 要有写权限，一个改动一个 PR 时用不到它 |
| CI 触发 | 开 PR 就跑 pull 和 Lint；`ciflow/trunk` 加跑 trunk | 开 PR 只跑 pre-commit 和 DCO；`ready` 之后 `/ci run` | 要等人放行，见下一节 |
| CI 规模 | 219 项检查 | 88 项检查，按改动路径选任务，部分任务到 AMD 卡上再跑一遍 | 由项目决定，自己控制不了 |
| CI 失败 | 2 个 docs 任务，很可能无关，用 `merge -i` 忽略 | 6 个任务，自己引入，修 3 个测试 | 归因和修复可以；`-i` 不行 |
| review 形态 | 4 小时内三条行内意见加总评，四天后点名请求再看 | 47 天沉默，社区成员两条长评论，maintainer 一条带代码的意见 | 逐条回复、点名请求再看，都可以 |
| 没有照做的意见 | 不加 cuBLAS 开关：相关 benchmark 都旧了，要先重测 | 不并入请求侧的修复：只修启动容量 | 可以。要给出理由，或指出该放到哪里做 |
| AI 声明 | 描述末尾一句；源码里的同一句被要求删掉 | 描述末尾声明，commit 带 trailer | 可以，而且必须写 |
| 合入 | `@pytorchbot merge`，由 `merge_rules.yaml` 校验批准人和必过检查 | maintainer 开 auto-merge，CI 绿后自动合入 | PyTorch 批准后作者自己评论 `@pytorchbot merge`；vLLM 由 maintainer 合入 |

Table: 两个走读逐环节对照，以及新人能不能照做

各条规则的写法、模板和例子，见[《做出一个能被合入的改动》](/landing-a-mergeable-change.html)。

### 2. 靠写权限的四件事，新人怎么办

| 走读里的做法 | 为什么新人不能照做 | 新人的替代做法 | 依据 |
|---|---|---|---|
| @nikitaved 接了一个没有 `actionable` 的 issue | 没有写权限的作者，PR 必须关联 `actionable` 的 issue，或写明哪位 maintainer 事先同意，否则自动关闭 | 先在 issue 下说明想做什么、怎么验证，请 maintainer 打标签；对方在讨论里同意了，就在描述里写 `Supported by @…` | PyTorch `CONTRIBUTING.md` 的 "Pre-conditions" 和 PR 模板 |
| 自己打 `ciflow/trunk`，trunk 立刻开跑 | 标签可以通过 `@pytorchbot label ciflow/trunk` 加上，但 workflow 没有被批准运行之前，CI 不会起 | 请 reviewer 点批准运行；不必自己记着加，评论 `@pytorchbot merge` 时 bot 会补上 `ciflow/trunk` | pytorch/test-infra 的 `pytorchBotHandler.ts` |
| `@pytorchbot merge -i` | "`-i` flag is only allowed for users with write permissions" | 先看 Dr. CI：归为无关的失败不会挡合入。归为 New Failures 的，把任务名、退出码、main 上同一任务的结果写成一条评论，请 reviewer 代发 | 同上；`CONTRIBUTING.md` 的 "Merging your Change" |
| @njhill 第一次发 `/ci run` | 作者只有在 PR 被批准或有 `ready` 标签之后，才能自己发 | 准备好了就点名请 reviewer 触发；有了 `ready` 之后自己发 `/ci run`、`/ci retry`，@92hyungjun 第二次就是自己发的 | vLLM `docs/contributing/README.md` 的 "What to Expect for the Reviews" |

Table: 靠写权限的做法与替代做法

### 3. 人人能做的七件事

1. **动手前查重，开着的时候再查**。@92hyungjun 写清了和 #41069、#35542 各差在哪；#48724 只在开出那天查过，后来就重复了。隔两周重跑一次 `gh pr list --search "<issue 编号> in:body"`。
2. **先把边界写成能验证的数字**。"50 块、49 块可用、784 个 token、要 800 个"，reviewer 不用读调度器就能判断对不对。
3. **复现要短，而且便宜**。用小模型和 `load_format="dummy"`，不用下载权重。
4. **范围收住，但说清剩下的归谁**。"I'd like to keep this PR's scope small"，同时指出 #52530 还剩哪几种情况。
5. **CI 红了先自己归因**。逐个写明意图、原配置、为什么失败、怎么改，再说明查过其他地方没有同样的问题。
6. **数字对齐**。注释、描述、表格里的同一个数字，提交前核对一遍。3200 和 3800 这种不一致，reviewer 第一眼就会问。
7. **点名问一位 reviewer**。PyTorch 等了一周、vLLM 等了 7 天就可以问。vLLM 的 `docs/community/reviewers.md` 列出了每位 reviewer 熟悉的方向，也可以到 Slack 的 `#pr-reviews` 频道问；用 `git log -5 -- <文件>` 能看到最近是谁在改。问的时候写一句这个 PR 改了什么、在等什么。

### 4. 今天重走一遍，哪些地方不一样

两个 PR 合入之后，规则变了几处，照着当时的页面做会走错：

| 环节 | PR 当时 | 现在（PyTorch v2.16.0、vLLM v0.35.0） |
|---|---|---|
| PyTorch 开 PR 的门槛 | #185344 的 issue 没有 `actionable`，作者有写权限 | 没有写权限又没有关联 `actionable` issue、也没写支持的 maintainer，自动关闭 |
| PyTorch 谁先看 | 直接是人 | 先过一轮自动 review，并且 CI 的失败都归为无关，才打 `ready for review`，轮到人看 |
| PyTorch 的描述 | 自由写 | 模板分开：Summary 只许人写，AI 的内容放 Agent details |
| vLLM 的描述 | Purpose / Test Plan / Test Result | Motivation / Modifications / Result / Details，外加一份清单，其中一项是有没有用 AI |
| vLLM 的 `/ci run` | 对当前 commit 直接起 CI | 分支必须包含目标分支的全部 commit；落后时 bot 先合并目标分支再跑，合并不了就不跑 |

Table: 两个 PR 之后变化的规则

最后一行意味着推新 commit 之前要先 `git pull`，因为 bot 可能已经往你的分支合并过一次。

这些规则一两年就会变一轮，换一个项目也全都不同。怎样自己查出一个项目现在的规则，见[《读懂一个新项目的贡献规则——以 SGLang 为例》](/reading-contribution-rules-of-a-new-project.html)。

## 七、贡献日志：复盘模板

贡献日志的最后一页，是按走读的格式复盘自己的一个 PR。无论它合入了、还在等、还是关掉了，都按同样的表填。前面几节的事实可以照抄 GitHub，时间戳从 `gh` 取，不要凭记忆；"时间去了哪里"只有作者自己能填，合入当天就写。

```markdown title="PR 复盘模板"
# 复盘：<OWNER/REPO> #<N> — <标题>

## 0. 事实
| 项 | 值 | 来源 |
|---|---|---|
| 链接 / 作者 / 状态 | | gh pr view N --json url,author,state |
| createdAt / mergedAt（或 closedAt） | | gh pr view N --json createdAt,mergedAt,closedAt |
| 规模（文件数 / +/-） | | gh pr view N --json files,additions,deletions |
| 关联 issue / RFC | | 描述中的 Fixes # |
| 标签（谁打的、何时） | | gh api repos/O/R/issues/N/events |
| 进入版本 | | git tag --contains <sha>；gh api repos/O/R/releases |

## 1. 起点
- issue 开出时间、报告者、标签；动手前 issue 下已有的讨论；有没有被部分修复过
- 在 issue 里留过什么、maintainer 回过什么（引用原文，注日期）

## 2. 阅读
- 必须读懂的文件（≤ 5 个）与找到它们的 rg 命令（写出在哪个目录执行）
- 读错或漏读了什么（事后从 review 意见反推）

## 3. diff
- 每个 hunk 一句话：改了什么、为什么
- 有意避开的更大改法，以及是谁提出、为什么不做

## 4. 测试与数据
- 新增 / 修改的测试文件与用例名；本地运行命令与结果
- benchmark 或前后对比：硬件、shape、方法、数字；呈现在描述的哪一段

## 5. CI
- 触发了哪些 workflow / Buildkite 任务（gh pr checks N）
- 每次失败：任务名、原因、是自己的还是 main 的、怎么处理、花了多久

## 6. review
| 时间 | 谁 | 意见（≤ 2 行原文） | 自己的回应 | 结果（采纳 / 讨论后维持 / 待办） |
|---|---|---|---|---|

## 7. 合入之后
- 进了哪个版本；后续改动 / revert（gh pr list --search "N"）

## 8. 时间去了哪里
| 阶段 | 起止 | 时长 | 归类（等 review / 等自己 / 往返 / CI / 自己的工作） | 可省？怎么省 |
|---|---|---|---|---|

（PR 之前的时间也算：从决定做到开 PR）

## 9. 下次省什么
- 三条以内，每条对应上表一行
```

两个走读填出来的"下次省什么"：

- **PyTorch #185344**：提交前用描述里的数字校对一遍代码注释；署名句只留在描述里。
- **vLLM #47272**：第 8 天点名问一位最近改过这个文件的 reviewer；看到 `needs-rebase` 当天处理；提交前用 `rg` 搜一遍 `tests/` 里踩在新边界上的配置。

## 八、本文小结

### 1. 要点回顾

- **怎样查已合入的 PR**：PyTorch 由 bot 推 commit 并关闭 PR，要查 `label:Merged`；vLLM 查 `is:merged`。
- **PyTorch #185344**：把写死的 `n ≥ 512` 换成随 batch 和 dtype 变的阈值。
  - 3792 个点选对 97.5%，选错最多慢 1.81 倍。
  - review 的三条意见都关于注释；一个更大的建议被说明理由后搁置。
  - 两个很可能无关的 docs 失败挡住合入，靠 `merge -i` 放过。
  - 进 v2.13.0；到 v2.16.0，大部分形状已由自定义 kernel 接管。
- **vLLM #47272**：启动检查少算一个 null block，刚好相等时请求永远跑不完。
  - 分配仍用全部显存，检查和 auto-fit 改用减掉一块之后的显存。
  - maintainer 一条意见把 auto-fit 也收进来；六个 CI 失败都是自己引入的。
  - 没赶上 v0.28.0，进 v0.29.0。
- **时间**：PyTorch 的在数据和验证，是正常成本；vLLM 的约 40 天在等 review、9 天在等 rebase，作者能做的是早点名、早 rebase。
- **新人能照做的**：查重、写清边界、短复现、收住范围、自己归因 CI、数字对齐、点名问人。直接起 `ciflow`、`merge -i`、第一次 `/ci run` 要请有权限的人。

### 2. 本篇涉及的文件位置

| 项目 / 版本 | 路径 | 与走读的关系 |
|---|---|---|
| PyTorch v2.16.0 | `aten/src/ATen/native/cuda/linalg/BatchLinearAlgebra.cpp` | `get_lu_factor_solver_backend`、`lu_factor`、`REGISTER_CUDA_DISPATCH(lu_factor_stub)` |
| ^^ | `aten/src/ATen/native/BatchLinearAlgebra.cpp` | `TORCH_IMPL_FUNC(linalg_lu_factor_ex_out)`、`lu_factor_stub` |
| ^^ | `aten/src/ATen/native/cuda/linalg/BatchLinearAlgebraLib.cpp`、`BatchLinearAlgebraLibBlas.cpp`、`LinAlgBlas3Kernels.cu` | `lu_factor_looped_cusolver`、`lu_factor_batched_cublas`、自定义 kernel |
| ^^ | `aten/src/ATen/native/native_functions.yaml` | `linalg_lu_factor_ex` |
| ^^ | `aten/src/ATen/Context.h`、`torch/backends/cuda/__init__.py` | `linalgPreferredBackend`、`preferred_linalg_library` |
| ^^ | `test/test_linalg.py` | `test_linalg_lu_family`、`test_linalg_lu_solve` |
| ^^ | `.github/merge_rules.yaml` | "Linear Algebra"、"Core Maintainers" |
| ^^ | `.github/pytorch-probot.yml` | `ciflow_push_tags` 含 `ciflow/trunk` |
| ^^ | `.github/workflows/{pull,trunk,lint,lint-bc,tsan,check_mergeability_ghstack,docs-build}.yml` | #185344 触发过的 workflow，以及现在的 docs 构建 |
| ^^ | `.github/PULL_REQUEST_TEMPLATE.md`、`AI_POLICY.md` | 关联 issue 或支持的 maintainer；Summary 与 Agent details |
| ^^ | `CONTRIBUTING.md` | PR lifecycle、Pre-conditions、Merging your Change |
| vLLM v0.35.0 | `vllm/v1/core/kv_cache_planning.py` | `get_kv_cache_configs`、`_auto_fit_max_model_len`、`_check_enough_kv_cache_memory`（v0.28.0 在 `kv_cache_utils.py`） |
| ^^ | `vllm/v1/core/block_pool.py` | `BlockPool.__init__` 的 `null_block`、`get_usage` |
| ^^ | `vllm/config/cache.py` | `num_gpu_blocks_override` |
| ^^ | `tests/v1/core/test_kv_cache_planning.py` | 本 PR 留下的两个用例 |
| ^^ | `tests/v1/e2e/general/test_async_scheduling.py`、`test_context_length.py`、`tests/v1/sample/test_logprobs.py` | 被修正的三个测试 |
| ^^ | `.buildkite/test_areas/misc.yaml`、`engine.yaml` | 任务、`source_file_dependencies`、AMD 镜像 |
| ^^ | `.github/PULL_REQUEST_TEMPLATE.md`、`.github/mergify.yml`、`.github/CODEOWNERS` | 描述模板；`bug`、`needs-rebase`、`kv-cache-manager` 标签；自动请求 reviewer |
| ^^ | `docs/contributing/README.md`、`agent-workflow.md`、`release_process.md` | 签名、AI 声明、标题、7 天可 ping、`/ci run`；查重命令；发布与 cherry-pick |
| ^^ | `docs/community/reviewers.md` | reviewer 名单与各自熟悉的方向 |
| GitHub | pytorch/pytorch #185344、#181999、#190329、#190661、#195439 | PR、issue、后续改动 |
| ^^ | vllm-project/vllm #47272、#35541、#41069、#35542、#52530、#48724、#61183、#53558 | PR、issue、前置修复、相邻 PR、后来的重构 |

Table: 本篇涉及的文件位置

## 九、自测

1. 在 PyTorch 仓库怎么找已合入的 PR？为什么 `gh pr list --state merged` 不对？

   <details markdown="1"><summary>答案</summary>

   PyTorch 的合入由 pytorchbot 完成：把 commit 推到 main，再关闭 PR，所以 PR 状态是 closed 不是 merged。要用 `gh pr list --state closed --search "label:Merged"`，或在 commit 里找 `Pull Request resolved:` / `Approved by:`。

   </details>

2. float64、batch=16、n=1024 的方阵，按 #185344 的规则选哪个库？描述里的验证表说这一格选对了吗？

   <details markdown="1"><summary>答案</summary>

   阈值是 `16600 × 16 × isqrt(16) = 16600 × 16 × 4 = 1062400`，`1024 × 1024 = 1048576`，小于阈值，选 cuBLAS。误判清单里有这一格：RTX 5090 上慢 1.18 倍、L40 上慢 1.16 倍，cuSOLVER 更快；A100 和 H100 不在清单里，说明在那两种卡上选对了。

   </details>

3. 一共 64 块、每块 16 个 token，`max_model_len=1024`，修复前后启动时各发生什么？`max_model_len=-1` 呢？

   <details markdown="1"><summary>答案</summary>

   1024 个 token 要 64 块。修复前检查拿 64 比 64，通过，请求长到第 1009 个 token 时要第 64 块，拿不到，永远重试；修复后可用 63 块，启动时报 `ValueError`，提示最长 1008。设成 `-1` 时，修复前 auto-fit 选 1024，一样会挂死；修复后选 `63 × 16 = 1008`。

   </details>

4. #185344 合入前，`pull` 里两个 docs 任务失败。为什么只能说"很可能无关"？新人遇到同样的情况，能不能像作者那样处理？

   <details markdown="1"><summary>答案</summary>

   退出码 127 是"命令找不到"，PR 只改一个 `.cpp`，看起来无关；但重跑仍失败，而同期抽查的 main 运行都是绿的，日志又过期了，没法证实。作者用的 `@pytorchbot merge -i` 要写权限，新人要把任务名、退出码和 main 上的对照写成评论，请 reviewer 代发。

   </details>

5. vLLM 那个 PR 开着的 49 天 18 小时里，哪几段是作者自己能缩短的？各怎么做？

   <details markdown="1"><summary>答案</summary>

   三段：等 review 的约 40 天，第 8 天起可以点名问一位最近改过这个文件的 reviewer，或到 Slack 的 `#pr-reviews` 频道问；等 rebase 的约 9 天，看到 `needs-rebase` 当天处理；第一轮 CI 的失败，提交前用 `rg` 搜出踩在新边界上的测试。能缩短多少没法保证，但这三件事都不需要权限。

   </details>

[^q0]: 花在完全不同的地方，但都不在写代码上。**PyTorch #185344**：从 issue 到 PR 的 27 天，推断主要在采 3792 个点的数据；PR 开着的 5 天 6 小时里，约 4 天是补测，等 review 只有约 1 天 5 小时。**vLLM #47272**：PR 开着的 49 天 18 小时里，约 40 天在等 review，约 9 天在等作者 rebase，作者工作与往返约 10 小时，CI 约 3 小时。详见[第五章](#五核心问题时间去了哪里)。
[^q1]: **正常成本**：PyTorch 的数据与补测，性能规则没有这份数据没法批准；vLLM 的两轮 CI 和等 maintainer 放行，由 GPU 预算决定；合入后等下一版。**可以省的**：vLLM 那边 47 天没有点名问过人、冲突放了 9 天、一轮本可以避免大半的 CI 失败；PyTorch 那边只有不到一小时的注释往返。详见[第五章](#五核心问题时间去了哪里)。
[^q2]: 能照做的：开着的时候也查重、把边界写成数字、给短复现、收住范围、自己归因 CI 失败、核对数字、点名问一位 reviewer。不能直接照做的：接没有 `actionable` 的 PyTorch issue、打 `ciflow` 标签直接起 CI、`merge -i`、第一次 `/ci run`，这些要先请 maintainer 同意或代发。详见[第六章](#六新人能照做哪些)。
