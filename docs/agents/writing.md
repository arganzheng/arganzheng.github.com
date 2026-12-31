# Writing and revising posts

Read when: writing or revising any post (structure, rigor, voice, when a figure / table is needed,
titles, footnotes, tips, code blocks). Drawing the figure itself: `docs/agents/figures.md`.
Series members / dates / pinned checkouts: `docs/agents/series.md`.

## Post structure

- Length is not a target; rigor and organisation are.
- 取舍只看两件事：这个内容要不要讲，是不是该在这篇讲。都是就讲清楚，不因为篇幅长而压缩；不是就移走或去掉，
  写明去处和理由。
- Order: (update note) → intro with the post's core question → `## 一、总览` (ends with
  本文的章节安排) → body (`##` Chinese numerals, `###` Arabic) → `## N、本文小结` →
  `## N+1、自测` → `[^qN]:` footnote definitions.
- No `## 下一篇` section. Write a transition paragraph only when it says something a link cannot
  (what the next part picks up and why). Posts split into 上 / 中 / 下 always need
  the whole-topic mainline, 承接 paragraphs and closing summary of `series.md`「Multi-part posts」.
- Body-post 「一、总览」: keep the 本文的章节安排 table; open with a short paragraph on why the post
  is organised this way (the organising axis, e.g. 「按类型信息的流动：表达 → 分发 → 消费」). No
  overview material there: no 「本文的读者与读法」, no 「语言标准与版本基线」.
- Every AI-series body post (not coding-interview, not recaps) opens 「一、总览」 with a 主线
  Mermaid: `%% 图：本篇主线：…`, `flowchart TB`, exactly one title + list box per body chapter
  (not 小结 / 自测) with `（第N章）` in the title, never several chapters in one box; edges saying
  how one chapter leads to the next; a lead paragraph saying why the post is organised this way;
  then **说明** with a linked item per box. Chapters that belong together (the post's own
  grouping) sit in a `subgraph` titled with the group and its chapter range, coloured by
  `classDef` per group (template: `2026-06-28-rdma-and-gpudirect`). The figure is the post's
  outline and must carry information: 2–4 `• ` points per box, each naming what the chapter shows
  or concludes; never a bare title or one vague word. A `subgraph` title states the group's own
  line (what it covers and what it settles: 「用锁保护：能管任意多的数据，代价是要排队（第二、三章）」),
  not a label (「零件」, 「加锁」). Exception: chapters that
  are parallel alternatives (strategies, frameworks or methods covered one by one, e.g. TP /
  PP / EP / CP) are not chained, which would read as a sequence: they share one box titled with
  the group and its chapter range, one `• ` item per chapter with `（第N章）`, its points as `◦ `
  sub-items. A content figure that only
  labels nodes with chapter numbers is not a 主线; content figures already in the 总览 stay where
  they are unless they add nothing. If the chapters do not form a line worth drawing, fix the
  organisation with the author first; never draw a figure over a bad structure.
- A heading names its subject (「它在一层里占了三分之二」 → 「FFN 占一层参数的三分之二」).
- A post title names the post's subject or its organising thread, not a list of its chapters (a
  list goes stale as chapters are added or removed).
- Whether a topic is its own chapter depends on its importance and independence, not on its
  current length: an important, self-contained topic gets its own chapter and is expanded until
  it carries it; a dependent detail becomes a subsection of the chapter it serves.
- Alternatives are 方案一 / 方案二 / …, each stating what it solves and what it does not; never
  「近似」.
- One subsection answers one question: a `###` section that answers several, or runs past four or
  five paragraphs, is split into `#### 3.1 …`, each heading naming what it answers.
- Side material goes in a `> [!NOTE] 标题` callout, not in the main line: how real code writes it,
  where a name comes from, a proof, a compute-saving trick, a likely misreading. Test: the main
  line still reads through without it. A concept the main line uses later never sits in a callout.
- A worked example names the formula it computes and shows every intermediate value, never only
  「各算一遍」 plus the result. Template: `2026-03-27-transformer-architecture-from-a-sentence-to-the-next-token`.
- A chapter's 小结 is its own last subsection (`### N. 小结`), never a bold line inside another.
- No 「实践建议」 chapter that restates the body: runnable code goes into the chapter it
  implements; take-away steps go at the end of 本文小结 as `**落地顺序**：` + numbered list.
- No 「源码与字段」 `<details>` folds: what explains a figure, a field the reader writes, how to
  configure a component or how a mechanism works goes in the main text.
- 配套代码: the lab path appears once, in a 「配套代码」 paragraph after 本文小结, nowhere earlier.
- Hardware honesty: each map's 配套代码 section (and the labs README) states what runs on a
  laptop CPU / MPS and what truly needs an NVIDIA card (05 CUDA, 06 NCCL) or many cards (07,
  09 verl). 「千卡 / H100」 figures are accounting, not requirements: say so where it matters, not
  a generic "no GPU needed".

## Series overview (总纲) template

- Sections: 内容简介 → 为什么写这个系列 → 系列的整体主线 → 章节结构与分章导读 (each post gets
  its questions) → 贯穿全系列的实践线 / 源码阅读线 (tables with links) → 前置要求与说明 → 最终目标.
- Not in an overview: 「阅读路径建议」; 「怎么学 / 材料 / 顺序」; a 「下一步做什么」 paragraph at
  the end of 最终目标 and 「本系列的边界」 (both belong to the recap's 下一步); a history paragraph
  (「这一层原来是一篇导读 / 这个系列的前身」); a 前置要求 row for something the series itself teaches.
- Version baselines (C++20, PyTorch v2.14.0, vLLM v0.35.0 …) are stated once, in the overview.
- Overview posts have no 自测.

- The parts of a language series are named after language topics (对象与所有权, 并发, 工具链), like a language book's
  table of contents, not after the journey of an example (看清算子内部, 接进运行中的系统).

## Guiding questions (`[^qN]`) and 自测

- Every guiding question the post raises is answered in a `q` footnote: `[^q0]`, `[^q1]`, …
  numbered in reading order. All body posts, overviews and roadmaps of the algorithm and Infra
  series carry them.
- Guiding question = a question the text poses and then answers: the bold core question in the
  intro, a `> **…？**` lead-in under a chapter heading, a `核心问题：` line in an overview's
  分章导读 or a roadmap's 逐层说明, a question the 小结 / 「回答核心问题」 chapter returns to.
- Marker goes right after the 「？」 (inside the `**…**` when bold), one per independent question.
  A multi-clause question sharing one answer may carry one marker; its definition then answers
  every clause in order.
- No marker on: question-shaped headings (a marker changes the heading id), 自测 / 练习 / 面试题
  (they have `<details>` answers), a `核心问题` immediately followed by a labelled `**结论**` /
  `**答案**` paragraph (series recaps), table cells, code / output / Mermaid text, rhetorical
  asides.
- Definitions go after the last body section (after 「下一篇」 if present). Each is a checkable
  answer of one to several sentences (numbers, conditions, yes/no with the reason), never
  「见下文」, ending with 「详见[第 N 章](#anchor)」 links (anchor = the `<h2 id>` kramdown generates;
  check `_site`).
- A post with a chapter titled 「回答核心问题」: footnote numbers must match that chapter's.
- Adding a question earlier means renumbering later ones: `tools/qfootnotes.py --fix` renumbers,
  `--check` verifies (every `[^qN]` has exactly one non-empty definition, no unused definition,
  reading order).
- The `q` prefix matters: `fn:q…` footnotes get no hover card (click jumps to the bottom) and the
  list is labelled 「本文引导问题答案」 instead of 「脚注」. Do not use `q…` names for explanatory
  footnotes.
- Do not add a folded 「核心问题的答案」 `<details>` block after 小结.
- Answers to a post's own core questions are `[^qN]` footnotes, never inline tips.
- 自测: 3–10 questions per body post, each with a checkable answer (a number, a shape, a yes/no
  with one reason); no open questions.
- Each answer sits directly under its question in its own block, as the list item's continuation
  indented 3 spaces: `<details markdown="1"><summary>答案</summary> … </details>`.
  `markdown="1"` is required for KaTeX / lists inside.

## Rigor

- Version/date rule: a post may only cite software versions (and facts about them) released
  before the post's front-matter date. Check the tag date with `git log -1 --format=%cs <tag>`
  before pinning.
- Dates and times in posts are Beijing time (北京时间, UTC+8): never write 上海时间 or UTC.
- Pin an explicit tag (「NCCL 2.28.9」, 「PyTorch 2.12」, 「vLLM v0.23.0」), never 「近期主线」 or a
  local checkout. Per-series pins and checkout paths: `docs/agents/series.md`.
  - Exception: what the post must explain is in no tag (the project stopped tagging, or the pinned framework
    itself locks a commit). Pin the full commit hash, preferably the one the series' framework locks, and put a
    note where that material starts: which version / commit each part uses, its date, and why. The same note is
    required when one post uses two versions of one project (an older one for the principle, a newer one for
    what replaced it).
- Self-contained post: the companion script is for reproducing, not understanding. Never
  「脚本里的 X」 / 「见 train.py 第 N 行」 / "see the lab to learn what X is". Paste the code the
  prose needs (the 20-line loop, the model definition, `get_batch`) and refer to those blocks.
- No 「本机」: never 「本机没有 libtorch，输出标注为预期」, 「（本机就有）」, 「本机 macOS ld64 的实际
  输出」. Name the environment (「在 M2 MacBook、clang++ 18 上」).
- No invented output. A shown result is either output actually produced (state the environment)
  or data from a paper / official docs / a widely accepted benchmark (cite source and date).
  Never a made-up 「预期」 / 「示意」 transcript presented as if run; a clearly labelled illustrative
  sketch not dressed as program output is fine.
- Chart data that is illustrative, not measured, says so in the caption（示意）.
- Every bandwidth figure says 单向 or 双向（合计）: in prose, lists, table headers, figure labels
  and slides. A table may state it once in the column header.
- No revision history in posts, recaps, footnotes or slides: never 「旧文章里的 X 已改名」,
  「旧资料里常见的参数已不存在」, 「本文原来…」, 「（旧名 … 已没有）」. State the pinned version's
  facts only; deprecated flags / metric names absent from the pinned version are not mentioned.
  Changes of the software itself (vLLM V0 → V1, an ABI switch removed in PyTorch 2.x) stay when
  they explain something.
- Why a series sits where it does is stated directly, not as a change: never 「它曾在本图作为
  选修……到 2026 年这个理由不再成立」 / 「地图最初把它列为…」.
- Across series, link backward only: a post may link to an earlier-dated post of another series,
  never to a later-dated one (only exception: roadmaps, see `series.md`). If a later series covers the
  topic, explain what this post needs in place, or put it in an earlier series. Within a series, pointers to
  later posts are fine.
- In-series pointers are titles with links, not numbers:
  `[《Scheduler》](/scheduler-batch-and-fairness.html)`, never 「第四篇」 / 「（04）」 / a 「机制见」
  column of numbers with a legend. `[第一篇：标题](url)` labels in recap tables are fine.
- Section names take 「」, not 《》 (《》 is for posts, series, books), linked or not:
  `[「与算法工程师地图的关系」](#…)一节`.
- No invented letter codes for components: write API Server / EngineCoreProc / WorkerProc every
  time, not 进程 A / B / C, 「A 侧」, 「B → C」, in prose, tables, figures and slides. Letters only
  for interchangeable examples (Request A / B / C).
- Abbreviations get full name + Chinese (or an inline tip) at their first occurrence in the
  running text; a tip in an overview table or inside another tip does not count. Later
  occurrences carry no expansion. Example:
  `peft（Parameter-Efficient Fine-Tuning，参数高效微调）`.
- Sweep the whole post for first occurrences, including platform and part names (HGX, SXM, DIMM,
  UPI, BAR). Sort each one: a concept the post or its series depends on gets full name + a
  one-line meaning in the text and is explained in full where the post treats it (point there);
  any other term gets a tip.
- Key derivations get the loop next to the formula: when a formula hides a summed index (a `∑`
  is an inner `for`; `2mnk`; `∂L/∂W = XᵀG`; `softmax(QKᵀ)V`), add 3–8 lines of plain Python
  loops.
- Java analogies only when exact (tensor = flat buffer + strides, broadcasting = stride 0,
  backprop = error attribution down the call stack, dropout = chaos engineering). Do not add
  gradient descent = PID / rate limiter or weight decay = pool eviction.

## Technical terms stay technical

- Use the established term, never an everyday paraphrase in its place, in prose, figures, tables and decks:
  注册 (not 登记), 释放 / 获取 / 持有 GIL or a lock (not 放开 / 拿 / 拿着), 所有者 (not 主人),
  拷贝 / 引用 / 移动 (not 复制 / 借用 / 搬走), 引用计数归零 (not 最后一个离开), and API names such as
  `DispatchKeySet`, `thread_local` 守卫, `KernelFunction` as they are.
- A term too hard for the reader at that point gets a one-line explanation next to its first use (a sentence, a tip,
  or a short list under the figure). It is not removed.
- An everyday word is fine where no term exists (watchdog 往表里登记一条通信).

## Voice: no AI / lecturer phrasing

- Write the concrete statement: what the thing is, what number, where it is used. Cut sentences
  that only grade the reader or announce what the text is about to do.
- Banned (and anything of the same kind):
  - 「一个现实的标准」, 「出现时就是越界的信号」, 「……就过关了；遇到……也是回到这二十行想」,
    「本篇写出它」, 「一切机制都建立在一个事实上」, 「读的时候带着 L0 第八篇的置信区间」;
  - 「一个有用的读法：」, 「有一个有用的直觉：」, 「两个观察：」, 「一层的参数数一数：」,
    「数一数图里有几种……——六种」, 「两个不这样取的模型：」, 「先把……祛魅」,
    「接下来要说一件容易被忽略……的事」, 「更深一层的原因……一句话版本」;
  - a section heading that hides its subject.
- Write the way a person would say it: 「可以这么理解：」, 「算一下 GPT-2 一层的参数量：」,
  「这个取法没有限制，Llama-3-8B 和 Gemma 7B 就不是这么做的：」; or 「**说明**：」 + a list.
- Several observations are always a list.

## Lists, paragraphs, tables

- 「几点」 are written as points: when prose announces a count (三件事, 两个习惯, 五个对象), what
  follows is a numbered list from 1 (short items) or numbered sub-sections (long items), never
  one comma-joined sentence. Do not introduce an item the count did not announce.
- Long items are paragraphs, not list items: when each item is several sentences, write a bold
  one-line lead `**1、向下：一句话概括。**` (「1、」 not `1.`, so kramdown makes no list) followed
  by ordinary paragraphs; short sub-enumerations under it may be lists.
- The same holds for the 「**说明**：」 under a figure: points of one or two sentences stay a list;
  if any point needs an explanation, example, figure or table, write all of them as 「**1、…**」
  paragraphs, each with its own material directly below it (never after the whole list).
- A `；`-separated enumeration is a list, in prose and in cells:
  - prose 「X 有三个后果：A；B；C」 → lead-in line + ordered / unordered list, one item per `；`;
  - a table cell enumerating ≥ 3 items → one item per line with `<br/>` (the build turns
    `<br/>`-separated `<td>` into `<ul class="cell-list">`). Never write `<ul>` in a cell
    (kramdown escapes it). `<th>` is left alone;
  - do not turn such a table into a nested list, even when most cells are enumerations
    (章节安排 tables, per-post recap tables): the row/column grid is the point.
- A fenced `text` block whose lines are space-aligned columns is a Markdown table (concept ↔ post
  outlines, name / formula / where-used lists, numeric lookups, parameter-count / FLOPs sums,
  reading paths, shape ↔ meaning legends). Whenever a post is touched for any reason, scan its
  remaining `text` blocks for these.
- `text` stays only for what a table cannot hold: terminal output, multi-line calculations, and
  the ASCII exceptions in `docs/agents/figures.md`.
- Table syntax: numeric columns right-aligned (`---:`); formulas in cells as `$$…$$` with
  `\lVert \rVert` / `\Vert` / `\mid` (a bare `|` ends the cell); a repeated first-column value is
  merged with `^^` (rendered vertically centred).
- Table headers carry meaning: no one-character headers (「错」 → 「错误类型」; 「概念」 → 「对象」
  when the column holds objects).
- If a table's title says three but there is a fourth row, fix the title / text to four; do not
  drop the row.
- Content forms: CRD / config field lists → unordered list; 要点回顾 → nested list or a table
  whose cells hold lists; 源码 / CRD 位置 → table; a one-to-one mapping or an enumeration → table.

## When a figure is required

- 图文并茂: no walls of text. A concept about structure, flow, layout, or state over time
  (architecture, execution hierarchy, memory layout, timelines, decision trees, algorithm state
  evolution) is drawn; the diagram is the primary explanation, prose supports it.
- Before finishing, re-read section by section: "would a reader understand this faster from a
  picture?" If yes, add one.
- The test is gain, not coverage: the figure must show what the surrounding text / list / table
  does not (a mapping index ↔ storage, a concurrency relation, a branching decision, an evolving
  state). No decorative figures; no diagram that restates a list with arrows.
- Never a diagram for: reading-order suggestions, chapter outlines, "capability ladders" of
  questions, series roadmaps, anything linear or already a table. Overview / navigation posts
  need a table at most.
- After a batch of diagrams is added (parallel agents, a checklist), re-read each with the same
  question; a checklist item is a hypothesis, not a mandate.
- "The prose doesn't cover it" is no reason to drop a valuable diagram: if the concept belongs to
  the post's topic, add prose and diagram together. Skip only when out of scope or no gain.
- Mechanisms get a flowchart and a data-structure figure: next section.
- Placement figures (MIG slices) also show why an excluded placement is illegal.
- Series prerequisite posts (00·N) have at least one figure in every `###` section; the only
  exception is a section that is purely a lookup table.
- Which form (Mermaid / SVG / table / ASCII) and how to draw: `docs/agents/figures.md`.

## Mechanisms: flowchart + data-structure figure

程序 = 算法 + 数据结构。只有流程图，读者知道有哪几步，但不知道每一步具体操作了什么。讲原理时两者搭配：

- **流程图**（Mermaid）讲步骤：先做什么、后做什么、在哪里分支。
- **数据结构图**（手写 SVG）讲步骤读写的对象：有哪些对象、关键字段和值、谁指向谁、在哪块内存
  （显存、主机内存、共享内存）、谁写谁读；对象会变时画前 / 后。
- **两张图对得上**：用同一个例子、同样的名字和数值；放在同一节，图后的「**说明**：」写清哪一步
  改了哪个字段。
- **形象好懂**：数组画成带下标的格子，记录画成带字段的行，填真实数值，不画空框，也不把结构体的
  字段全抄上去。字段名用所钉版本源码里的真名。画法见 `docs/agents/figures.md`。

适用于讲底层怎样工作的小节（缓存、队列、图变换、内存复用、连接与缓冲、线程协作等）。没有状态的
判断流程、一两句能说清的步骤不用硬配。

改稿、拆篇时：

- 已有的内存 / 数据结构图和它的字段说明默认保留；要合并、挪走或删掉，按「no valuable content is
  lost」写明去处。原来只有流程图的机制，借这次补上结构图。
- 动笔前列一张「机制 | 流程图 | 数据结构图」表，空着的格子补上，或写明为什么不需要；汇报时附上。
- 对比页两边截同一个机制，原有的结构图要截进去，不要让读者以为图丢了。

## Titles for figures and tables (all posts)

- Every figure and every table has a title. The page shows 「图 N：title」 / 「表 N：title」; a bare
  「图 N」 / 「表 N」 in a rendered post is a defect to fix.
- Image: the alt is the title (`![学习率调度与 batch 增长](…)`), never empty or a file name.
- Mermaid: first source line `%% 图：…` (after any `%%{init}%%`), or `title:` in Mermaid front
  matter.
- Table: a paragraph right after the table, `Table: …` or `表：…`.
- A title is a noun phrase saying what the reader is looking at (「三种并行方式的通信量对比」): not
  a sentence, not the section heading repeated, no trailing period. Never hand-write the number.
- No `|` in an image's alt text (`![… |log Z| …](/img/…)`): kramdown reads the line as a table
  row and the image never renders. Write 「log Z 的绝对值」 or 竖线. `check-render.cjs` fails the
  page on it (`rawMd`).

## Footnotes and inline tips

- Explanatory footnote (hover / click popup beside the reference): `概念[^name]` and
  `[^name]: 解释内容` (full Markdown allowed).
- Inline tip (1–2 sentences, dashed underline + `?` icon), any of:
  - `[概念](# "tip: 解释文案，支持 **加粗**、\`代码\`")`
  - `[概念](#){: .tip data-tip="解释文案"}`
  - `{% include tip.html text="概念" tip="解释文案" url="可选更多链接" %}`
  - `<span class="inline-tip" data-tip="解释文案">概念</span>`
- Tips must not contain `"`, nor `|` inside a table cell (use `∣` U+2223 for absolute values).
- The one test for a tip: is the concept the subject of this passage, or a bystander? A tip is
  for a term that merely appears (总变差距离 while explaining KL; 感受野 while listing CNN topics).
  If the passage is explaining the concept (definition, analogy, why it works), that is body
  text, however short. The same term is a tip in one post and body text in the post that owns it.
- A term the passage is not about (Jinja, PPL, ridge point, Jacobian, SP) gets a tip at its
  first appearance.
- Parenthetical glosses of a term become tips: `[总变差距离](# "tip: total variation distance，…")`,
  not `总变差距离（total variation distance：…）`. Same for a term used before its own post explains
  it (name the post in the tip). Keep the parenthesis when it is part of the argument (a number,
  a formula step).
- External `http(s)://` links are styled and opened in a new tab automatically; add nothing.

## Code blocks

- Code and prose must be linkable: in a multi-line block discussed piece by piece, mark lines
  (`# ①`, `# ②` … or trailing comments) and refer to the marks.
- 「逐行解释」 = a code block followed by a numbered list ① ② …, not a table.
- A block that defines classes / functions and is followed by printed output also shows the
  calling code that produced the output.
- Pseudo-code or arithmetic that lived in an ASCII figure goes in a code block or list right
  under the figure.
- `{%` / `{{` inside code (PTX asm, printf formats, regexes, Java / C++ nested array initializers
  like `int[][] DIRS = {{1, 0}, {-1, 0}}`, Go / Jinja templates) must be wrapped in
  `{% raw %}` … `{% endraw %}`, or Liquid fails the whole build.
- Inside `<div class="code-tabs" markdown="1">`, put the `raw` pair around the offending fenced
  block only (`raw` cannot nest).
- Before building, grep new posts: `rg -n '\{\{|\{%' _posts/<new>.md`.

## Table captions and merged cells

- Every table gets a caption under it: 「表 N：标题」 (「表 N」 when untitled), numbered in document
  order, independently of 图 N.
- Write the title Pandoc style — a paragraph right after the table starting with `Table:` or
  `表：` (`表1：` also works, the number is dropped; inline markup kept):

  ```
  | a | b |
  |---|---|

  Table: 各调度器对比
  ```

- HTML tables can write `<caption>` directly.
- Merged cells: a body cell that is only `^^` (MultiMarkdown) is merged into the cell above it
  (`rowspan`); `^^` under a header row stays text; `` `^^` `` in code is not a mark.
- A titled table's reader comments anchor to the title (stable while the title is); an untitled
  one anchors to the header row and 「表 N」 renumbers.

## Code block titles and numbering

- Write the title on the fence, MDX style:

  ````
  ```cpp title="Dispatcher::call 的完整签名"
  ```
  ````

- Blocks are numbered 「代码块 N」; fences with no language or `text` / `txt` / `plain` /
  `plaintext` (shell output, logs, trees) are 「文本块 N」 — two independent sequences; panels of
  one `.code-tabs` group share one number.
- A titled block's reader comments anchor to the title (stable across edits to the code); an
  untitled one anchors to its first line.

## Front matter, layouts, callouts, links

- Callouts: a blockquote starting `[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]` or
  `[!CAUTION]` (`_plugins/callouts.rb`, `less/callouts.less`).
- A callout's title must not contain inline code
  (bad: ``> [!NOTE] Java 经验参照：straggler 与 `CyclicBarrier` ``): the plugin's `MARKER` captures
  the title as `([^<\r\n]+)`, so everything from the first backtick drops into the body as a
  separate paragraph. Write the identifier as plain text in the title, or rename the title.
- `category:` is `life` (essays; `/life/`, `[Life]` in the archive) or absent (tech; paginated
  home). There is no `meta` category: docs about the blog are plain posts.
- `pinned: true` leads home page 1.
- Layouts: `post` (default), `header-post` (hero image; `header-img`, `header-bg-css`,
  `header-mask`, `header-img-credit(-href)`), `keynote` (header is an `iframe` of a slide deck;
  `navcolor: invert` for light decks; demo post `keynote-layout-demo`). `redirect_from:` works.
  `tools/new-post.py` scaffolds a post / draft.
- `visibility: private` = author-only post; the HTML is still deployed publicly, so not secrecy.
- Every post needs tags: an untagged post is never recommended in related posts (same category
  only, shared tags weighted by rarity).
- `[[…]]` Bear-style title / slug and heading wikilinks work (`_plugins/wikilinks.rb`) and count as
  backlinks; `==文字==` becomes `<mark class="md-hl">`.
- The stale notice (≥ 3 full years since `updated`, else `date`) is skipped for `category: life`
  and `stale: false`. Setting `updated: YYYY-MM-DD` resets it (and feeds `dateModified`).
- Optional front matter: `updated: YYYY-MM-DD`, `description:` (SEO text; priority
  `description` > `subtitle` > excerpt), `license: false` or an own `license:` map.
- Posts never need `date:` (only to order several posts on the same day). Permalink is
  `/:title.html`; renaming it orphans the post's comments (one discussion per `page.url`).
- Reading time shown = body without code blocks / 450 chars per minute.

## Every revision: check whether the versions are still current

- Whenever a post is revised, for any reason, first compare its pinned frameworks with the latest
  stable releases (tags + release notes) and with what is mainstream now.
- Something the post teaches was removed, replaced, renamed or changed its default: refresh the
  post to the latest stable version in the same change (large ones: list them and ask first).
- Nothing the post covers changed: leave the pin, and say in the report which versions were checked.
- An implementation that is gone is replaced by the current mainstream one, not just deleted.
- One version set per series. Never upgrade one post of a series alone: list what the whole series needs, ask, and
  publish the upgrade in one go.
- A refresh covers the whole series consistently: body posts, overview pins, recap, deck, and the
  pins listed in `docs/agents/series.md`.
- Site-wide version set (series agree with each other, not only inside one series):
  - vLLM v0.35.0 everywhere; vllm-ascend v0.35.0rc1. Move all series together, and only when vllm-ascend has the
    matching release.
  - Inference, kernel and operator series: PyTorch v2.14.0, Triton v3.8.0, CUTLASS v4.7.1, CUDA Toolkit 13.2.1 (the
    set vLLM v0.35.0 is built with).
  - Training, PyTorch, communication and contributing series: PyTorch v2.16.0 (torchtitan v0.5.0 needs a recent PyTorch; the
    contribution workflow changed in v2.16.0). Their
    overviews say why it differs from the inference series.
  - A series still on an older version moves to this set when it is next revised, whole series at once.

## Every revision: check whether the selection is still right

- Separate from the version check: comparing pins only finds frameworks the post already covers, not a
  mainstream one it misses. Do both whenever a post is revised, for any reason.
- List the frameworks / approaches the post covers (chapters, comparison tables), then search the web for what
  is mainstream in that area now; do not answer from memory. Cite the source of adoption claims, and say so
  when the only source is the vendor.
- Decide for each: abandoned or no longer mainstream → replace it or cut it to a sentence; mainstream but
  missing → add it; the 「什么场景选哪个」 advice → still holds, or rewrite it.
- A new chapter, a different main framework or a separate post: propose the options and where it goes, and
  wait for the author's answer. Content worth keeping that is taken out moves to another post.
- A changed selection updates the overview, recap, deck and the pins in `docs/agents/series.md` in the same
  change.
- The report says which alternatives were checked, which were added, and which were left out and why.

## Every revision: no valuable content is lost

- 原文有价值的内容不能丢：不一定留在本篇或本系列，但必须有去处。Every passage, figure, table and code
  block of the old text ends in one of three ways: kept here; moved, to a named post; dropped, with
  the reason (wrong, duplicate, or outdated and unimportant).
- 内容归哪篇只看它属于哪个主题，不看哪边写得全。Check both directions: move out what belongs to
  another post's topic, and move in what another post wrote about this one's.
- After the rewrite, go through the old version passage by passage. Candidates:
  `ruby tools/versions-diff.rb <slug>/<date>` (matches wording only, so judge each one by reading).
- Moved to a post that is not written yet: save the original text with a checkbox in a persistent
  directory, tick it when it is moved in. "Moved" without a target post counts as lost.
- Content that was wrong is not kept, but the report says what was wrong and what replaced it.
- Valuable content with no fitting place, or doubt about keeping it: list it separately in the
  report and let the user decide. Never drop it silently.
- The report has a table: 补回 / 移到哪篇 / 不保留及原因 (`review.md`「Keep the old version」 has the
  matching `removed` list).

## Version rule: update-note exception

- When no usable version predates the post (no tag, or the only tag is months stale), or a
  newer version differs from the one at writing time in a way that matters for the features the
  post covers: cite the newer version and put a note as the first line of the body:
  `> **更新 @YYYY-MM-DD**：本文 X 部分基于 vA 刷新；其余源码引用仍以 … 为准。`
- Do not just roll the post back to the older version. Before choosing, read the release notes
  in between and diff the source the post cites; moved files, renamed internals and APIs the
  post does not mention do not count.
- Use it sparingly; list only the projects actually refreshed; one version set per project per
  post. Refreshing means re-verifying every claim about that project, never mixing two versions.
- Re-dating a series to an earlier date does not roll its pins back: keep them (or upgrade them
  when a newer version has features worth refreshing) and put the update note on the overview and
  on every post whose pins now postdate its date. Wording:
  `> **更新 @YYYY-MM-DD**：本文引用的是 X vA（YYYY-MM-DD 发布）。文章日期只表示阅读顺序，所以可能早于文中版本的发布日期。`
- A version's date is its GitHub Release date (UTC). Where a table needs tag / commit dates, say so.

## Source citations

- 有助于理解的源码要补上，对文章内容没有帮助、只会增加读者负担的删除。
- Do not `cd` into a checkout that ships its own AGENTS.md (`/Users/argan/Code/codex`,
  `/Users/argan/Code/deepseek-harness`, and the ones in the version-rule block): its rules leak
  into the session.

## Math and prices

- Inline math is `$$…$$` (kramdown turns it into `\(…\)`); a single `$` is literal.
- Literal prices in prose are escaped, outside math: `\$2.5`, `\$10 / \$50`.
- No bare `|` inside inline `$$…$$` in a paragraph (`|A \cap B|`, `\sum |w_i|`,
  `\mathbb{R}^{|\theta|}`): kramdown turns the paragraph into a header-less one-row table.
  Write `\lvert … \rvert` / `\lVert … \rVert` (escaped `\|` also survives).
- Audit after a build: `rg -l --multiline '<table>\s*<tbody>' _site --glob '*.html'`; hits
  should only be old posts with intentional header-less tables.
- Keep math out of `##` / `###` headings: the sidebar OUTLINE shows raw `\(…\)`.

## Code tabs

- `<div class="code-tabs" markdown="1">` around several fences: each direct fence becomes a
  panel labelled by its language. The reader's choice is page-wide and remembered; a group
  lacking the preferred language shows its first panel.
- File tabs: `<div class="code-tabs" data-labels="a.h|a.cpp|main.cpp" markdown="1">`, one label
  per panel (files of one small project in one language). Such a group switches on its own
  (not page-wide, not remembered); each fence still carries its own `title=`.
- Highlight comments anchored in a hidden panel stay hidden until that tab is chosen.

## Line numbers

- Every fence with ≥ 2 lines shows line numbers, ```text and untyped ones included. Mermaid is
  skipped.
- Per block, IAL on the line before the fence: `{:.lineno}` forces (one-liners),
  `{:.no-lineno}` hides (ASCII art whose left edge matters).
- Numbers are CSS counters, never text: copy, 划线 quotes, search index and WeChat export do
  not see them. `第 N 行` in prose stays plain text (no auto-linking).

## Code refs (`!ref`)

- In the fence, a comment line of its own `# !ref name` marks the next line; `# !ref name +N`
  covers N more lines. Comment leaders `#` `//` `--` `;` `%` `/* */` `<!-- -->` all work; name
  matches `[A-Za-z][\w-]*`. The directive line is dropped from the output (not counted, copied
  or indexed).
- In the prose, a plain link `[说明](#name)` points at it. A block with refs always shows line
  numbers. WeChat export appends 「（第 N 行）」.
- Names are per post. A name used in several blocks (code-tabs panels) gets its id on the first
  only; JS picks the visible panel.
- `!ref` never linked → build warning. Link to a missing ref → lychee fails `npm run check`.
- Trailing-comment form (`x = 1  # !ref a`) is unsupported.
- A directive inside a multi-line string / block comment is left as text.
- Keep the line before a column-0 `# !ref` free of a trailing `# comment`: Rouge merges
  consecutive comment lines into one token, the directive disappears and lychee fails on the
  missing fragment (an indented `# !ref` is safe).
- `{:.no-refs}` on a block keeps directives verbatim (for showing the syntax).
- New posts use `!ref` when a paragraph explains specific lines, instead of trailing `# ①`
  markers plus a table mapping ① to a sentence. Old posts with ①②③ comments keep working as
  plain text.
- Code a paragraph explains line by line: one statement per line. No
  `opt.step(); sched.step(); opt.zero_grad()` on one line and no `if …: f()` one-liners when
  the prose refers to the parts separately. No blank first / last line inside the fence.

## Cross-post pointers

- Name the thing, never a coordinate. Bad: 「L0 第五篇第七章」, 「第三篇第四章」. Good:
  《算法工程师的数学》的《从最大似然到交叉熵》第七章 "softmax"; or link the post directly; or
  drop the pointer and say the thing in place (one sentence per term is usually cheaper).
  Within a post, 「本文第六章」 is fine.

## Depth standard 「小白能看懂」 (every expanded series)
to every expanded series)

- Every mechanism goes 具体小例子 → 图 → 逐符号公式 → 10–40 行手写实现（带行标、与
  scikit-learn 对数、贴真实输出）→ 在 LLM 里哪出现. Goal: a beginner needs no other material.
- A prerequisite the post relies on (导数、梯度、转置、特征值、期望、方差、似然、标准误、hash …)
  is explained in place the first time it is used (a sentence or a `tip:`), never 「见 L0 第 N
  篇」. Cross-series pointers are fine only for further reading.
- Every formula gets a hand-checkable example with 3–10 numbers (a table the reader can redo on
  paper) before the code runs it on real data; reuse the same toy numbers across the post.
  Verify toy numbers with a one-off NumPy run.
