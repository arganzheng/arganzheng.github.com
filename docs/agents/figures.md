# Figures: Mermaid, SVG, matplotlib

Read when: adding, converting or fixing a figure in a post (choosing the form, Mermaid syntax and
layout, hand-written SVG, matplotlib series figures, render checks). Whether a figure is needed
at all, and titles / alt text: `docs/agents/writing.md`.

## Choose the form

- Figures are Mermaid or SVG, not ASCII art. ASCII only when it genuinely says it better: a
  call-stack tree whose indentation is the information, a one-line `A → B → C` that belongs in
  the sentence. Timelines, memory layouts, state machines, data-flow boxes in a `text` block are
  drawn. Boxes drawn with `┌─┐│` that are really a figure → SVG.
- Cell-exact maps (byte / sector maps, bank mappings, reduction trees, thread→address tables): an
  older rule keeps them as monospace `text` (alignment matters, Mermaid renders them badly); the
  later ASCII→SVG rule draws memory layouts. Follow the later rule for new work.
- Boxes + arrows with no geometry (a flow, a fan-out, a state loop, a list of steps, a decision
  tree, a call chain A → B → C across components) → ` ```mermaid ` flowchart, never hand SVG and
  never a table.
- Architecture: keep an existing Mermaid component / object figure as it is; do not redraw it as
  SVG. When readers need to see where things run, add a runtime-view SVG next to it with
  concrete nodes (`cp-1`, `node-1`, `node-2`, real IPs, Pods, processes, sockets, devices).
  Exception: when Mermaid cannot lay out what the figure means (two columns that must line up row
  by row, boxes with no edges that are really a data structure), redraw it as hand SVG. A new
  request's steps across components may be added as a Mermaid `sequenceDiagram` with concrete
  names and values; an existing flowchart stays a flowchart.
- Hand SVG when geometry or arrangement carries meaning: time axes, memory / block / slot
  layouts, a table aligned row by row to a state machine, log-axis plots, dense grids; steps in
  one column and the data structures they read / update in another; an arrow into a whole
  container rather than its first step.
- Data-structure figures for mechanisms are hand SVG: records with field rows, arrays with index
  cells, graphs with real node names, a cut line, a highlighted cell, before / after the step.
  Use the real class / field / node names of the pinned source. Examples (PyTorch 07):
  `…-dynamo-outputs.svg`, `…-joint-graph.svg`, `…-grad-fn-node.svg`, `…-fusion-buffers.svg`.
- How data changes step by step (packing, repacking, tiling, indexing, accumulation): draw the
  arrays with the real values in the cells, not empty boxes with a shape label. Preferred form;
  use it wherever it fits. Colour one small group of values and keep that colour from the first
  step to the last; draw a neighbouring column as contrast; elide the rest with `…` / `⋮`; label
  indices, shape and bytes. Cells sit where they are in memory (8 consecutive rows of one column
  stay a column). Follow the figure with one item that walks the coloured values through. Values:
  the post's running hand-computed example. Example: `low-bit-linear-layer-operators-memory-steps.svg`.
- A one-to-one mapping, an enumeration, or a 3-row 「层 | 关注点」 box diagram is a Markdown table
  (`Table:` caption after the table), not a figure.
- Timing-accurate interaction (overlap and durations matter, e.g. CPU scheduler vs GPU worker):
  one time axis, one row per component, colour blocks per segment, cross-row calls as vertical
  arrows landing exactly on block boundaries, a loop-back arrow for 「下一步」, sub-steps as an
  ordered list under the figure (never stacked inside the blocks); no swimlanes. Message order
  without timing → `sequenceDiagram` (above).
- Brief for a diagram pass over a post: `tools/diagram-brief.md`.

## Converting or redrawing an existing figure

- Keep the original's position and every fact in it. Say why whenever content (not just form)
  changed.
- Carry over every edge, loop-backs included. Check decisions against the source: a `min()` is a
  box, a branch is a `{}` diamond.
- Correctness beats fidelity: check each figure against the pinned source and the post's text;
  when the original is wrong or vague, redraw it right and say what changed. A note saying
  something is replaced / connected is drawn, not written beside it.
- Keep original symbols that carry meaning (`…`, `=`).
- ASCII tables converted by script break identifiers (`all-gather`, `ProcessTopology`) and shift
  cells: re-read every converted row column by column against the original.
- Rebase conflict inside a converted block (e.g. a renumbering changed 「第 N 篇」 in the old
  ASCII): keep the converted version, apply the new numbering, and check the post's 「第 N 篇」
  set equals origin/master's before pushing.
- Show the user the rendered result, not the source: render and look at it first.

## Mermaid: syntax and pitfalls

- Rendered by `_includes/rich-content.html` (Mermaid 11.17.2).
- Reserved words break parsing as node IDs and as `classDef` names: `end`, `call`, `click`,
  `style`, `class`, `default`, `graph`, `o`, `x`.
- Always quote labels. Literal `[` `]` `{` `}` → `#91;` `#93;` `#123;` `#125;`. `<br/>` for line
  breaks inside quoted labels.
- `sequenceDiagram`: one message per line, no `;` inside.
- `~~~` invisible links force row / column order; `classDef` for colours.
- Nodes with no edges between them share one rank and line up perpendicular to the flow; chain
  them with `~~~` to stack them.
- `timeline` clips long Chinese labels: use a flowchart with a subgraph per era.
- `xychart-beta` needs this init to be legible (default palette is near-invisible, default
  height 500):
  `%%{init: {"xyChart": {"width": 760, "height": 340, "plotReservedSpacePercent": 60},
  "themeVariables": {"xyChart": {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%`.
  Axis labels are not entity-decoded: write 「不到 1K」, not `<1K`.
- Never build an init line with Python `%d` formatting: it eats the `%%`.
- `tools/mermaid-lint.py` (`check-render.cjs` runs it for `slides/` sources only; run it by hand
  on a post) fails flowcharts with a bare ID used in an edge, an isolated labelled node, or a `{}` decision with no outgoing edge.
- `node tools/mermaid-list-lint.cjs <post.md>…`: boxes with 「• 」 lines that will not render as a
  list (uses the regexes in `_includes/rich-content.html`; no browser).

## Mermaid: layout in an article

- Default to `flowchart TB` for chains and decision trees; split overly tall graphs.
- An LR chain of more than ~4 labelled nodes renders as a strip (article column 835 px; the SVG
  is scaled to fit). Use LR only for ≤ 4 nodes or for two-column pairings (`A1 --> B1`,
  `A2 --> B2`, … with no `~~~` chain: in LR a `~~~` chain puts the rows side by side).
- Two side-by-side panels: `flowchart TB` with `subgraph … direction LR` and `P1 ~~~ P2` between
  the subgraphs. A subgraph's `direction` is ignored once an edge crosses into one of its nodes
  from outside: connect subgraph to subgraph.
- Two labels on one arrow: one above, one below. Every connector has a visible target box.

## Mermaid: box text

- Every new multi-line flowchart box gets a title line: `A["<b>标题</b><br/>内容"]`, a short noun
  phrase (what the box is), detail on the following lines; formulas as `$$…$$`. What stays
  plain: *Mermaid: node titles, node lists, math in labels* below.
- A flowchart box is title + unordered list by default. Whenever a post is touched, read every
  Mermaid flowchart in it and convert boxes that are:
  1. a title followed by two or more plain centred lines → `• ` items;
  2. one body line listing separate things joined by 「 · 」「、」「；」
     (`融合 · 内存规划 · 代码生成`) → one `• ` item each;
  3. two or more lines with no title → add `<b>标题</b>` and list the rest.
- Second level: a `◦ ` line is a sub-item of the `• ` line above it (indented one level, one
  size down; `span.mmd-li2`). Use it where one box lists several things that each have their
  own points, e.g. parallel chapters merged into one 主线 box: `• 张量并行（第三章）` then
  `◦ 每层两次 all-reduce`. Every body line still needs a marker.
- Leave alone: a title with a single short body line (stays centred), a single-line box, `{}`
  diamonds, edge labels, a line that is one chain or expression (`mm → add → relu`,
  `i → max(add(i), 0)`: one item, never split at the arrows).
- Never split a line at: 「：」 or anything after it (`行为优化：编译规则、降成本、提一致性` is one
  line), 「+」 (`pre-norm + 两次残差相加`), 「/」 (`梯度 hook / reduce-scatter`), a 「，」 inside one
  sentence (`普通优化器，更新 fp32 分片`). A line kept for one of these keeps its 「、」 too. Never
  turn part of a line into a lead line of its own under the title (`各自轮询：` + list).
- Content does not change in such a pass.
- Then add `%%{init: {"flowchart": {"wrappingWidth": 440}}}%%` (or whatever keeps every item on
  one line) and look at the render: an item that wraps is shortened or split into two items.
  `node tools/mermaid-wrapped-items.cjs <url>…` lists wrapped `.mmd-li` items and titles;
  `node tools/mermaid-natural-size.cjs <url>…` prints each figure's natural size (wider than
  835 px = scaled down).
- `SITE=<site> node tools/mermaid-title-overlap.cjs <slug>…` counts edge labels that touch or
  overlap a subgraph title (prints the figure caption and the two texts, then `TOTAL`); expect 0.
- Series-deck diagrams are exempt from the list rule (too tall on a 1280×720 slide). Deck
  diagram sizing: `docs/agents/decks.md`.

## Hand-written SVG: file conventions

- Path `img/in-post/<post-slug>-<name>.svg` (or `.png`), embedded as
  `![alt](/img/in-post/…)`.
- Root carries `width` and `height`, not only `viewBox`: otherwise the `<img>` lays out 0 × 0
  and only the caption shows (`check-render.cjs` fails it: `zeroImgs`).
- ≤ 760 px wide; `role="img"` + `<title>` / `<desc>`; inline CSS.
- Generator scripts stay outside the repo: `~/Desktop/blog-compare/_tools/svg-gen/`
  (`_svglib.py` is the shared helper).
- Formulas: `<text data-tex="…">`, then `tools/svg-mathtext.py` typesets them as real
  `<text>` / `<tspan>` runs (idempotent; reruns from the stored `data-tex`). Code identifiers
  stay monospace.
- Fonts: `tools/svg-embed-fonts.py img/in-post/<name>.svg` subsets and embeds Noto Sans SC +
  DejaVu Sans Mono so `<img>` does not depend on the reader's OS. Needs `fontTools` + `brotli`
  and the Noto fonts: a sibling `arganzheng/ai-learning-labs` clone's `fonts/` dir, or
  `FIGTEXT_FONTS=<dir>`; `DEJAVU_MONO=<path>` / `DEJAVU_MONO_BOLD=<path>` override the mono fonts.
- Order: `svg-mathtext.py` first, `svg-embed-fonts.py` second.

## Hand-written SVG: layout rules

- Shapes: rectangles for time segments, resources, matrices, HBM / KV blocks and containers;
  rounded cards only for structural nodes; row / axis labels are plain text, not boxes.
- Boxes are compact and sized from measured text, never by counting characters: render the texts
  with the embedded fonts, read each `getBBox().width` in Chrome, then box width = widest line ×
  1.04 + 2 × padding; padding 14–18 px, equal on both sides. Widths fit their text; sibling boxes
  in one column may share one width; multi-column boxes have even gaps.
- Sibling boxes in one column share one width: the P90 of all text lines in that column (titles
  and list items), not the longest line. The few longer lines wrap inside the box at 「，、；：」,
  then between words, never inside a word or a number with its unit; a list item that is two
  facts is two items. Gaps between
  paired columns are as wide as the connector labels need, not stretched to fill the canvas.
- Box title (the first line naming the box: a package path, a component): bold (500–700), one
  size up (e.g. 15 / 13 px), centred, a few px more space below.
- Box body: one line → centred under the title; several lines → a list (`•` or `1.`)
  left-aligned at the box's left padding, not a centred block. Line height 1.4–1.6 (as tight as
  `svg-collide` allows). Inside a list item use 「、」 between names, not 「·」.
- Sibling boxes share one text alignment (left).
- Separate things inside one box (Request A / B / C in a batch) get their own small boxes.
- Multi-line or hierarchical text inside a box is a (nested) left-aligned list inside the box,
  not a list under the figure.
- Arrows start and end on element edges (arrowhead tip on the border, ≤ 4 px) and run straight;
  visible shaft ≥ 16 px.
- A table inside an SVG is one continuous grid with shared borders, not a stack of one-row boxes.
- Explanations sit beside the element they describe or go into the body text; no floating note
  boxes. Annotation lines do not wrap; if one must, indent the continuation to the first
  character after its label.
- Canvas height = last element + a margin, computed, never a hand-tuned constant.
- A title line longer than ~2/3 of the canvas is split into two lines (readers' macOS fonts run
  wider than the Linux render).
- Text in a segment is centred in that segment.
- Overlaying one partition on another (rank shard boundaries over parameter boundaries): segment
  widths proportional to the original's cell counts; overlay lines in their own colour at
  exactly the x of the boundary they mark, labelled.

## Hand-written SVG: checks

- `node tools/svg-collide.cjs img/in-post/<name>.svg` must pass (same CDP / Chrome setup as
  check-render). It flags: text leaving its enclosing rect or the viewBox; text–text overlap;
  non-dashed lines / paths crossing text; labels off-centre in their box by > 1.5 px;
  `marker-end` arrows with visible shaft < 16 px; arrowheads stopping 4–60 px short of every box
  edge, line or label.
- Fix the layout by hand (widen the rect, shorten the label); never weaken the checks.
- `node tools/svg-measure.cjs <file.svg> <out.json>`: rendered width of every `<text>` (key
  `class|text`), for sizing boxes in a generator. `node tools/svg-png.cjs <file.svg>…`: 2× PNG
  next to each SVG, for eyeballing.
- A container `<rect>` holding several independent labels opts out of the centring check only
  with `data-no-center` (containment still applies).
- Eyeball pass for label collisions: open
  `http://localhost:4000/img/in-post/<name>.svg` in the CDP Chrome, screenshot, view the PNG. No
  text may cross a box or the canvas edge.

## Step-through animations

- Use one when the point is how data moves over time across storage levels or threads (a
  reduction, a shuffle, a pipeline) and a static figure would need the reader to replay it in
  their head. Topology, layouts and comparisons stay static figures.
- Try a static figure first: one concrete example, arrows for who writes / reads what. If that says
  it, no animation (a write-then-read through index arrays is a static figure).
- One animation = `img/in-post/<post-slug>-<name>.svg` + `<post-slug>-<name>.steps.json`,
  embedded on its own line with
  `{% include anim.html name="<post-slug>-<name>" title="图题" %}`. Player:
  `js/anim.js` (format in its header), loaded only on pages that have one.
- The SVG is the finished state and must read as a static figure on its own (no JS, RSS, print,
  exports and decks show it): give each stage its own row instead of overwriting a cell; a slot
  that really is overwritten is drawn a second time with both values. All hand-SVG rules and
  checks above apply to it.
- Every element a step reveals is a `<g id>`; the step table lists per step `show` (ids),
  `move` (id → the element it flies in from), `merge` (id → the elements whose values combine
  into it: use it wherever a value is computed from other threads' values, so the motion shows
  who is added to whom), `fx` (connectors that fade after the step),
  `caption` (one or two sentences, with the concrete numbers on screen) and optionally `code`
  (the one source line the step corresponds to). Elements no step shows are scenery.
- Shrink the example until every number can be checked by hand (4 warp × 4 lane, not 32), use
  real values, and state the real scale in the figure.
- Follow the post's code step by step; a step the code has but the animation leaves out is
  named in a caption.
- The generator writes both files (`~/Desktop/blog-compare/_tools/svg-gen/`); never hand-edit
  ids in one of them only.
- Checks: `python3 tools/anim-lint.py` (in `npm run check:fast`);
  `node tools/check-render.cjs <slug>` must print `animErrs=0`; eyeball every step with
  `~/Desktop/blog-compare/_tools/shot-anim.cjs`.
- The post's deck shows the SVG as a plain image.

## matplotlib series figures (`ai-learning-labs`)

- Drawn in `ai-learning-labs` (`deep-learning-foundations/_plot.py` + each post's
  `case_*_toys.py figures`), written to `img/in-post/*.svg`. Math must look like the post's
  KaTeX, not ASCII.
- `register_noto()` must run before any Text is created (`font.family` is fixed at Text
  construction).
- Italic letters only inside formulas (equations, expressions, 「变量 = 值」): `$p$ = 0.659`,
  `$K$ = 64`, `$z=wx+b$` (whole equation one math run), `$p-y$`, `$dL/dx$`, `$dW_1$`.
- A letter named in prose / a label stays upright (「逐层算 z、a」, 「输入 x（4×4）」).
- Stay upright: digits, units (s, ms, GB), operators, words (softmax, loss, max), multi-letter
  abbreviations (TP, ReLU, GELU, MSE, CE), code identifiers. `_`-prefixed code identifiers
  (`_ParamAndGradBuffer`) are plain text.
- Needs `$...$`: `^` / `_` scripts, Greek letters, `\top`, `\hat`, `\sqrt`, `\partial`, `\odot`.
  Greek letters that are variables always go through mathtext (`$\tau/2$`, `$\theta$`), never
  plain Unicode; unit prefixes such as `μ` are the exception.
- `check_math_needed` rejects a `$...$` of only ASCII digits / operators, and a variable+value
  run like `$K=64$`: split into `$K$ = 64`. A whole variable equation (`$z=wx+b$`) is legal.
- Scientific notation `$10^{-3}$` or `$2.5\times10^{-4}$`, never ASCII `e-`. Minus sign `−`.
  Convolution `∗` (U+2217).
- Plain-text `=` has spaces on both sides (`check_plain_text` blocks `\S=` / `=\S`; `==`, `:=`,
  `_`-prefixed identifiers exempt). `×` in arithmetic has spaces (`4 × 3 = 12`); shapes stay
  tight (`128×784`). Vectors `[0.6, −1.2]`, no numpy repr.
- Any string containing `\` is a raw string (`'$\tau$'` turns `\t` into TAB).
- Rewrites: `'dW1 = X^T G_H'` → `r'$dW_1 = X^\top G_H$'`; `v_hat` → `$\hat v_t$`; `g^2` →
  `$g^2$`; `sqrt(2L)` → `$\sqrt{2L}$`; `[128,256]` → `$128\times256$`.
- Never fall back to `x^T`, `_hat`, `^2`, `sqrt()` or `*` because the CJK font lacks the glyph
  (it has no `²`, `ŷ`, `−`, subscripts): use mathtext. The missing-glyph check only scans
  non-ASCII characters outside `$...$`.
- `collide()` must pass: text–text, text–segment, box–box, text–data-line, text inside the
  canvas. `center_in_rects` (runs before it) centres all text in a rect by ink union (top/bottom
  margin difference ≤ 1.5 px; horizontally too when `ha=center`). Resolve conflicts by changing
  the layout, never by loosening a check.
- `check_arrows`: visible arrow shaft ≥ 16 px.
- A container patch that should not be centred: `patch._no_center = True`.
- Do not clip data to fake a y-range: set `ylim` and let the axes clip.

## Render and verify

- Check in a real browser, light and dark, before pushing; `jekyll build` alone is not enough.

  ```bash
  jekyll serve --future &                              # http://localhost:4000
  ~/.claude/skills/browser/scripts/start.cjs           # Chrome with CDP on :9222
  node tools/check-render.cjs <post-slug> [<post-slug> ...]
  ```

- Post slug = file name without the date prefix and `.md`. Safe to run from several agents in
  parallel. Env: `SITE`, `CDP`. Needs the `ws` module (local `node_modules/ws` or the browser
  skill's copy).
- `widePre` detail: `node tools/code-width.cjs <url>` prints client / scroll width per code block;
  `python3 tools/code-width-estimate.py [--limit 847] <file>…` estimates line widths offline.
- Read the output, not only `[PASS]`: `sizes` — flag a diagram > 1600 px tall, < 450 px wide, or
  under ~250 px tall with more than a handful of nodes; `errTexts`; broken images; `zeroImgs`;
  `rawMd`; `widePre` (a `<pre>` overflowing horizontally).
- A PASS with `mermaid=0` on a page that has diagrams is vacuous. Any `pending` fails the page
  (slow CDN): rerun instead of trusting the other numbers.
- Also check `.mermaid-error` and eyeball each SVG's size.

## Mermaid: node titles, node lists, math in labels

- Math in Mermaid labels: write `$$…$$` inside a quoted label (`A["算力 $$C = 6ND$$"]`), like math
  in prose. In sequenceDiagram messages Mermaid renders it as MathML (browser math font).
- Node title: a multi-line flowchart box opens with `A["<b>标题</b><br/>内容…"]`. A parenthetical
  that belongs to the title line goes inside the `<b>`: `A["<b>标题（第七章）</b><br/>…"]`, not
  `A["<b>标题</b>（第七章）<br/>…"]` (`TITLE_RE` needs `</b>` directly followed by `<br/>`; the
  second form renders the whole line as plain text).
- Not a title, leave plain: `<b>名字</b>：一句说明` (inline emphasis); first lines longer than ~14
  CJK chars; a mid-sentence break (ends in `，、；` or next line starts with 且 / 或 / 并 …);
  code / trace steps with `=`; parallel lines (`× W_Q` / `× W_K`); decision `{}` diamonds.
  Single-line boxes have no title.
- Node lists: body lines that all start with `• ` or `1. ` become a left-aligned list
  (`A["<b>Scheduler.schedule()</b><br/>1. 计算 remaining tokens<br/>2. 分配 Token Budget"]`).
  Write a box's steps / fields that way instead of centred lines.
- A box may open with plain lines and end with a run of list lines — formulas first, then notes
  (`A["<b>② attention</b><br/>$$a = …$$<br/>• K、V：…<br/>• 无参数"]`): the list becomes a
  smaller left-aligned note list.
- A subgraph with no edge to the outside is laid out on its own and Mermaid flips its direction
  (TB → LR): give every such container `direction TB` / `LR` explicitly.
- Edges in a 主线 figure join chapter boxes, not subgraphs: never retarget an edge at the
  subgraph to keep its label off the subgraph title. The loader moves such labels
  (`clearClusterTitles()` in `_includes/rich-content.html`).
- SVG-text exports (公众号 / 富文本 / Word / 下载 SVG) drop `<b>` and turn `$$…$$` into Unicode
  text; only the HTML export keeps styled titles and KaTeX.
- The 放大 lightbox applies to content images >= 200 px natural width not inside `<a>`.
- Mermaid: fan-outs (one node → 4+ children) get squeezed at article width. Write DFS traces as
  vertical chains; use `flowchart LR` only for a tree whose leaves should stack vertically.
 
- Hand-drawn SVG figures for the transformer series are generated by
  `../ai-learning-labs/transformer-and-llm/tools/gen_*_svg.py` into `img/in-post/`. Eyeball an
  SVG with `qlmanage -t -s 1480 -o /tmp <svg>` (renders `/tmp/<name>.png`).
