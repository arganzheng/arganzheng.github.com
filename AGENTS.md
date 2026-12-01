# AGENTS.md

## 交流语言

用户用中文交流时，一律用中文回复：对话里的回复、总结与报告，以及划线评论 / Discussion / Issue 下的回复都用中文（2026-11-11：「以后如果我用中文跟你交互，你一律用中文回复我。包括划线评论也是一样」）。代码、命令、标识符照常保留原文。

## Build / preview

Jekyll 4.4.1 is installed against Homebrew's Ruby.
Homebrew Ruby (4.0) and Gem paths are configured in `~/.zshrc`; CI uses the same `ruby-version: '4.0'`.
Jekyll 4.4.1 pins `liquid ~> 4`, `rouge < 5`, `json ~> 2.6` — `bundle outdated` will keep listing those three until Jekyll 5.

`/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin`

A `Gemfile` is also present at repo root:

```bash
jekyll build            # or bundle exec jekyll build -> _site/
jekyll serve            # or bundle exec jekyll serve -> http://localhost:4000
```

### CSS and JS are build output — edit `less/` and `js/*.js`, then rebuild

```bash
npm install          # less 4 + clean-css-cli + uglify-js (devDependencies)
npm run css          # less/argan-blog.less -> css/argan-blog.css + css/argan-blog.min.css
npm run js           # js/*.js (post-page scripts) -> js/blog.min.js (+ .map)
npm run build        # both
npm run check        # tools/check.sh — everything CI checks, locally (see below)
npm run hooks        # once per clone: git config core.hooksPath .githooks (pre-push = npm run check)
npm run serve        # jekyll serve --future on http://localhost:4000
```

`less/argan-blog.less` is the single entry point; its `@import` order is the
cascade order (`blog` → `theme-overrides` → `inline-popups` → `comments` →
`extras` → `series` → `annotations` → `share` → `dashboard`). Every rule has a
Less source now — `theme-overrides.less` (page header, [TOC], outline panel,
wide-screen grid, post-layout navbar, diagram zoom, code copy) and
`dashboard.less` (`/admin/stats.html`) are the former hand-appended CSS,
kept as plain CSS. **Never edit `css/argan-blog*.css` or `js/blog.min.js` by
hand**: `tools/check.sh` (and so the pre-push hook) fails if they are not
byte-identical to what the sources produce (`npm run css -- --check`,
`npm run js -- --check`). `tools/css-compare.py a.css b.css` is a
cascade-aware semantic diff (final value per selector/property, plus
order-sensitive pairs) — use it when you touch the import order or migrate
rules, instead of eyeballing a textual diff.

History, for when an old commit looks odd: until 2026-09-15 the two CSS
files were hand-maintained and had drifted from each other *and* from Less
(e.g. the 2026-09-14 「字体优化」 body font stack / `font-weight: 450` reached
`argan-blog.css` but never the served `.min.css`); the Less-built bundle is
what has shipped since.

**Verifying a style/JS change means checking `_site/`, not the source.** The
browser (local `jekyll serve` and the user's eyes) reads `_site/css/*.css`;
that copy is only refreshed by a *successful* `jekyll build`. If the build
aborts (typically a `Liquid Exception` from an unrelated draft post), `_site`
silently keeps the previous output and the edit looks like it "didn't work".
Before reporting a CSS change as done: run `jekyll build`, confirm it printed
`done in …`, then `grep` the changed selector in `_site/css/argan-blog.min.css`
(or `curl` it from the local server). Never conclude from `lessc` compiling or
from the source file alone. A headless checker that reuses a Chrome profile
must also bypass the service worker (CDP `Network.setBypassServiceWorker`):
`sw.js` serves `?v=`-fingerprinted CSS cache-first, so a CSS file swapped
under an unchanged `?v=` keeps rendering the old rules (2026-11-12: a
new Mermaid title rule looked as if Mermaid ignored it while measuring).

### `tools/check.sh` (= `npm run check` = the pre-push hook)

Mirrors `.github/workflows/check.yml` so a bad push is caught locally
(~20 s): `tools/liquid-scan.py` (unescaped `{{` / `{%` inside fenced *or
inline* code in any post / draft / slide — inline backticks bite exactly the
same way), `css/` and `js/blog.min.js` up to date with their sources,
`jekyll build --future --unpublished --strict_front_matter -d _site-check`
printed `done in` (unpublished too, so a `published: false` post cannot park
a Liquid error or a dead anchor that surfaces the day it is published;
`_site-check/` is gitignored and leaves the `jekyll serve` `_site/` alone),
`tools/run-tests.sh` (every `tools/*.test.rb`, the Minitest suites of the
`_plugins/` text transforms — `code_titles`, `glossary`, `highlights`,
`table_rowspan`, `wikilinks`; CI runs the same script before the build, so
a new plugin test only needs to be dropped into `tools/`; pushing a change
to `check.yml` itself needs a `gh` token with the `workflow` scope —
`gh auth refresh -s workflow`),
`tools/fa-subset.py --check`, lychee offline over `_site-check` (skipped when
lychee is not installed, or `SKIP_LINKS=1`), `git diff --check`. Bypass once with
`git push --no-verify`. `tools/check-render.cjs` (headless Chrome) is not part
of it — run it by hand for posts with diagrams. `.githooks/pre-push` prepends
Homebrew's ruby / gems / bin to `PATH` before calling `check.sh`: GUI Git
clients (the IDE's push button) run hooks with a bare PATH, so `bundle`,
`lychee`, `node`, `rg` were not found and every push from the IDE failed
while the terminal passed (2026-09-16).

### Author Markdown paste extension

`tools/md-paste-extension/` is a standalone MV3 extension for pasting blog
Markdown into an editor that uploads pasted image files. Run its parser test
with `node tools/md-paste-extension/test/split.test.cjs`; the Playwright
textarea/CodeMirror/contenteditable harness is
`tools/md-paste-extension/test/harness/run.cjs` (requires Playwright and its
Chromium outside the site dependencies).

### Revising posts: commit to `master` by default; PR only on request

Since 2026-09-29 content revisions by an agent (fixing a post after reader
feedback, a 待修订 issue, a sweep over a series) are **committed straight to
`master` and pushed** — the user checks the result on the live site
(「直接提交吧，我线上再确认好了。以后默认不走 PR 方式了」). Still: run
`npm run check` (+ `tools/check-render.cjs` for posts with diagrams) before
pushing, reply on each Discussion comment / Issue with what changed, and
keep each commit's message listing the reader signals it answers. After each batch, hand the user a few 改前 | 改后 screenshots of changed passages (author, 2026-11-13: 「你每次做完要截取几个对比图我检查一下效果」) — old side built from a worktree of the base commit, new side a fresh build of HEAD, both served on `127.0.0.1` (the CDP Chrome zooms `localhost`). The user cannot open local files: serve an index page of the PNGs with `python3 -m http.server 4300` and expose it through a Cloudflare quick tunnel (`cloudflared tunnel --url http://localhost:4300`), then send the `*.trycloudflare.com` link. Every item on the page states 修改前 / 修改后 / 改了什么 / 为什么改 (author, 2026-11-14), and the report itself lists results, leftovers and open questions. If the
user's checkout is dirty in a file you need to touch, work in a separate
worktree and fast-forward `master` afterwards rather than editing their
working tree. The PR workflow below is kept for when the user asks for a
review (large rewrites, anything they want to read side by side first):

1. Work in a **separate worktree** so the user's checkout is untouched:
   `git worktree add ../arganzheng.github.com-rev-<topic> -b rev/<topic>`
   (we once had the user's commits land on an agent's branch because both
   used the same working tree). Commit there, `gh pr create`; the PR body is
   the summary and the sources (which passages / issues / instructions).
2. **Every changed section gets a reason.** Write `.review/notes.md`
   (gitignored) — `## _posts/<file>.md`, then `### <h2/h3 title>` + the
   reason (what was wrong, what the change does, what reader signal it
   answers); text before the first `###` is a file-level note — and run
   `tools/review.py <PR#> --notes .review/notes.md`. It posts one review
   with a comment on the first changed line of each section and prints the
   changed sections that still have **no** note (non-zero exit) — fix those
   before handing over. The same anchor rule (section → first hunk under
   that heading, `RIGHT` side, `LEFT` for pure deletions) is how the user's
   comments from the review page land on GitHub, so both sides of the
   conversation sit on the same lines.
3. The user runs `npm run review -- <PR#>` (see below), comments per section
   from the rendered page (→ PR line comments), approves / requests changes.
4. Read the threads (`gh api graphql` `reviewThreads`, or the page), reply
   on each with 采纳（见 commit …）or 不采纳 + why, push, and tell the user to
   re-run the page. Merge = publish (deploy runs on `master`).

`tools/review.py` (= `npm run review --`): `<PR#>` (merge-base..head,
fetches `pull/N/head` if needed), `A..B`, a single commit (`X^..X`), or no
argument (working tree vs HEAD). It `jekyll build`s both sides
(`--future --unpublished --drafts`, worktrees in `/tmp/blog-review/<sha>`,
output cached in `_site-review/<sha>/` — the working tree is always rebuilt),
cuts each changed post's article out of the built page between the
`<!-- article -->` / `<!-- /article -->` markers the three post layouts
emit (older builds fall back to `.post-container` heuristics), splits it
into top-level blocks, aligns them by text (`difflib`, then a similarity DP
inside replace runs), and renders each pair three ways — unified (new
markup with `<del>` text spliced in), left (old + `<del>`), right (new +
`<ins>`): word-level for prose (tags ride with the next word so each
side's markup stays balanced; `\( \)` / `\[ \]` math is one token so KaTeX
still renders it), line-level for code / Mermaid (plus the rendered
diagrams), row/cell-level for tables, item-level for lists; a block whose
text changed > 60 % is shown as old | new. Unchanged runs fold to 「… N
段未变」, one context block on each side, h2/h3 shown only when their
section changed. Pages go to `<head build>/_review/` and are served from
`http://localhost:4100/` (so `/css`, `/js`, `/img` resolve against the new
build); the page reuses the built post's `<head>` (site CSS + the
`rich-content` KaTeX / Mermaid loaders) and loads only `code-tokens.js` and
`inline-popups.js`, not `blog.min.js` (annotations / views / figures would
run against the diff). Its own chrome is `tools/review/review.{css,js}` —
not part of `less/` or the JS bundle. In PR mode the server also answers
`POST /_api/comment` (new line comment or `reply_to`) and `POST /_api/review`
(`gh pr review --approve|--request-changes`), all through the local `gh`
login. Rendering is faithful because it *is* the site's rendering; the
price is ~20 s per side to build.

## In-post figures (SVG)

Series figures are drawn with matplotlib in `ai-learning-labs`
(`deep-learning-foundations/_plot.py` + each post's `case_*_toys.py figures`)
and written to `img/in-post/*.svg`. Math in a figure must look like the
post's KaTeX, not ASCII (「SVG 图里的公式要像 LaTeX 一样」, 2026-10):

- `_plot.py` sets `mathtext.fontset = 'cm'` (Computer Modern),
  `svg.fonttype = 'none'` and registers Noto Sans SC — SVG 里输出真
  `<text>`，`save()` 用 fontTools 把用到的字符子集内嵌为 `@font-face`
  WOFF2（Noto Sans SC + cmr10/cmmi10/cmsy10/STIX），所以博客 `<img>`
  渲染不依赖读者机器的字体（路径轮廓文字在 `<img>` 里无 hinting，又细又
  锯齿）。`register_noto()` 必须在任何 Text 创建之前执行——`font.family`
  在 Text 构造时就定死了。字母只在公式里写斜体——即等式、表达式、
  「变量 = 值」这些场合：`$p$ = 0.659`、`$K$ = 64`、`$z=wx+b$`
  （整式一个 math run）、`$p-y$`、`$dL/dx$`、`$dW_1$` 这类梯度变量。
  行文/标签里点名一个字母照常写正体（「逐层算 z、a」「输入 x（4×4）」
  「每步在 V 类上推」）；卷积符号用 ∗（U+2217）。
  保持正体：数字、单位（s、ms、GB）、运算符、词（softmax、loss、max）、
  多字母缩写（TP、ReLU、GELU、MSE、CE）、代码标识符。数学里才需要
  `$...$` 的还有上下标 `^`/`_`、希腊字母、\top、\hat、\sqrt、\partial、
  \odot 等；科学计数法写 `$10^{-3}$` 或 `$2.5\times10^{-4}$`，绝不写
  ASCII `e-`；负号用 `−`；平文本 `=` 两边要空格（`check_plain_text`
  会拦 `\S=` / `=\S`，代码式 `==`/`:=`/`_`-前缀标识符豁免）；算式里
  `×` 带空格（`4 × 3 = 12`），形状写法 `128×784` 保持紧凑；向量写
  `[0.6, −1.2]`，不要 numpy repr。`check_math_needed` 会拒绝只有
  ASCII 纯数字/运算符的 `$...$`，也拒绝 `$K=64$` 这种「变量+值」整体
  math run——拆成 `$K$ = 64`；整组变量等式（`$z=wx+b$`）合法。
  希腊字母一旦是变量就必须走 mathtext（`$\tau/2$`、`$\delta/\tau$`、
  `$\theta$`），不要平写成 Unicode——无衬线希腊字母旁边是 CM 数学时
  字体混杂；`μ` 等单位前缀例外。含 `\` 的串一律用 raw string——非 raw
  串里 `$\tau$` 的 `\t` 会被 Python 吃成 TAB。`_ParamAndGradBuffer` 这类
  `_` 开头的代码标识符按平文本写；`d_g`、`e^2` 这种漏排会被检查拦住。
  例如 `'dW1 = X^T G_H'` → `r'$dW_1 = X^\top G_H$'`,
  `v_hat` → `$\hat v_t$`, `g^2` → `$g^2$`, `sqrt(2L)` → `$\sqrt{2L}$`,
  `[128,256]` shapes → `$128\times256$`, Greek letters as `$\beta$`, `$\lambda$`.
- Never fall back to `x^T`, `_hat`, `^2`, `sqrt()` or `*` because the CJK font
  lacks the glyph: the CJK font has no `²`, `ŷ`, `−`, subscripts — that is
  what mathtext is for. The missing-glyph check only scans non-ASCII
  characters outside `$...$`.
- `collide()` must pass: text–text, text–segment, box–box, text–data-line,
  text inside the canvas. `center_in_rects`（在 collide 之前跑）把一个
  矩形内的全部文字按墨迹并集整体居中（|上下边距差| ≤ 1.5px，ha=center
  时横向同样）；居中引起的布局冲突要改布局解决，不许放宽检查。
  `check_arrows` 要求箭头可见杆长 ≥16px。容器框不居中时给 patch 设
  `patch._no_center = True`。Do not clip data to fake a y-range; set `ylim`
  and let the axes clip.
- Hand-written SVGs: formulas use `<text data-tex="…">` and
  `tools/svg-mathtext.py` to typeset them as real `<text>`/`<tspan>` runs
  (Computer Modern mathtext for `$...$`, fraction bars as `<rect>`, ~0.3px
  same-colour stroke on CM/STIX glyphs); used fonts are subset-embedded as
  WOFF2 in `<style id="mathtext-fonts">` — rerunning is idempotent from the
  stored `data-tex` source. Code identifiers stay monospace.
- Hand-written SVGs also get fonts embedded so `<img>` doesn't depend on the
  reader's OS: `tools/svg-embed-fonts.py img/in-post/<name>.svg` classifies
  each `<text>` by effective family (sans/mono — attributes, inline style,
  `<style>` rules, ancestors) and weight (400 → Regular; 500/600/700/bold →
  500 Medium; monospace >= 600 → DejaVu Sans Mono Bold, `DEJAVU_MONO_BOLD`
  overrides its path), subsets Noto Sans SC Regular/Medium + DejaVuSansMono to WOFF2
  and injects `<style id="embedded-fonts">`, prepending `'SvgSans'`/`'SvgMono'`
  to every font-family. It needs `fontTools`+`brotli` and the Noto fonts:
  a sibling `arganzheng/ai-learning-labs` clone's `fonts/` dir, or
  `FIGTEXT_FONTS=<dir>` / `DEJAVU_MONO=<path>`; it exits with a clear message
  if they're missing. Run `svg-mathtext.py` first, `svg-embed-fonts.py` second
  (it skips `g.mathtext` subtrees).
- **Simple box diagrams are Mermaid, not hand-written SVG** (author,
  2026-11-12, on the Scheduler post: 「方框太大」「箭头没有连接上方框」「title
  跟下面的文字没有区分度」「我发现所有的简单框图都有这个问题」). A figure that is
  only boxes + arrows with no geometry (a flow, a fan-out, a state loop, a
  list of steps) is a ` ```mermaid ` flowchart: Mermaid sizes each box to its
  text, lands every arrow on a box edge, and gives the title / list styling
  below for free. The 13 such SVGs of vLLM 04 were converted on 2026-11-12.
  Hand SVG stays for geometry (time axes, memory / block layouts, tables
  drawn row by row) and for layouts whose arrangement carries meaning — steps
  in one column, the data structures they update / read in another, an arrow
  into a whole container rather than its first step (vLLM 04
  `scheduler-output-to-runner.svg` was converted to Mermaid on 2026-11-12,
  lost both, and was restored as SVG on 11-13). When converting a figure,
  carry over every edge — loop-backs included (the same round dropped fig.
  10's 「下一个 Request → remaining_tokens」 loop) — and check a decision
  against the source: a `min()` is a box, a branch is a `{}` diamond. When a
  hand SVG has boxes, the same rules hold:
  1. **Compact boxes, sized from measured text**: padding about 14–18 px
     around the text and equal on both sides; never size a box by counting
     characters — estimates left 80 px on one side and let the text touch
     the border on the author's Mac (2026-11-13). Generate twice: render the
     texts with the embedded fonts, read each `getBBox().width` in Chrome,
     then set box width = widest line × 1.04 + 2 × padding (the 4 % is for
     readers' glyph differences). Sibling
     boxes in one column may share one width.
  2. **Title**: the line naming the box is bold (500–700), one size up
     (e.g. 15 / 13 px), **centred**, with a few px more space below it.
  3. **Body**: one line → centred under the title; several lines → a list
     (`•` or `1.`), **left-aligned at the box's left padding** — not a
     centred block, which floated in the middle under a wider title (author,
     2026-11-13) — the author's chosen look, the same as Mermaid's
     `nodeLists()` (2026-11-13:
     「我喜欢 mermaid 版方框文字的 title 居中，列表左对齐的效果」). Line height
     about 1.4–1.6 (as tight as `svg-collide` allows for mixed CJK / code
     lines). Inside a list item use 「、」 between names, not 「·」, which reads
     as another bullet.
  4. **Arrows touch box edges** (arrowhead tip on the border, ≤ 4 px);
     `svg-collide.cjs` now fails a dangling arrowhead (check (e)).
  5. Several items inside one box that are separate things (Request A / B /
     C in a batch) get their own small boxes.
- Hand-written SVGs have no `collide()` — run `node tools/svg-collide.cjs
  img/in-post/<name>.svg` (same CDP/Chrome setup as check-render; flags text
  leaving its enclosing rect or the viewBox, text–text overlap, non-dashed
  lines/paths crossing text, labels off-centre inside their box by >1.5px,
  marker-end arrows whose visible shaft is <16px, and arrowheads that stop
  4–60 px short of every box edge, line or label — dangling) and make it pass —
  fix layout by hand (widen rect / shorten label), never weaken the checks.
  A container `<rect>` holding several independent labels opts out of the
  centering check only with `data-no-center` (containment still applies).
- Check light and dark rendering in a real browser before pushing
  (`node tools/check-render.cjs` + screenshots).

## Deploy

`.github/workflows/deploy.yml` builds with the Gemfile's Jekyll (4.4) and
publishes via `actions/deploy-pages` (Pages `build_type: workflow`; the legacy
GitHub-side Jekyll 3.10 build is off). Triggers: push to `master`, daily at
00:05 Beijing (so future-dated posts go live on their date — the build has no
`--future`), or manually. `timezone: Asia/Shanghai` in `_config.yml` decides
what "future" means. `Gemfile.lock` carries the `x86_64-linux` platform for the
runners (`bundle lock --add-platform x86_64-linux` after changing gems).
Pages has `https_enforced` on.

## CI

- `.github/workflows/check.yml` (push / PR touching posts, layouts, includes,
  data, img, js, css): `jekyll build --strict_front_matter`, then **lychee
  offline** over `_site/**/*.html` (every internal link, image and `#fragment`
  must resolve — this is what caught the phantom `/pwa/manifest.json`), then
  `tools/check-render.cjs` in headless Chrome for the posts changed in the
  push (or the 15 newest when only infrastructure changed; `workflow_dispatch`
  takes explicit slugs). `check-render.cjs` reads `SITE` / `CDP` from the
  environment and falls back to the browser skill's `ws` when there is no
  local one. Run the link check locally with `brew install lychee` and
  `lychee --offline --root-dir $PWD/_site --include-fragments --exclude '/tags/?#' '_site/**/*.html'`
  (`/tags/#x` anchors are excluded: lychee cannot check fragments on a
  directory index). Gotcha: lychee skips `<pre>`/`<code>` content and treats an
  unclosed `<pre>` *anywhere* — even inside a JS comment — as "rest of the
  document is verbatim", silently checking nothing after it. Never write a
  literal `<pre>` in inline script comments.
- Images: `img/in-post/` is WebP (`tools/webp-images.py` converted the old
  png/jpg/bmp in bulk and rewrote references; run it again for new large images,
  `--apply` to write). Site-level `img/*.jpg` stay JPEG (og:image targets).
  It sniffs the real format (a `.png` that is really a
  JPEG gets JPEG quality; 32-bit BMPs go through `sips` because `cwebp`
  rejects them). Screenshots wider than ~1600 px are worth an extra
  `cwebp -resize 1600 0` — the article column is 750 px. Site-level `img/*.jpg` stay JPEG (og:image targets).
- `.github/workflows/d1-backup.yml` (Sundays, or manual): `wrangler d1 export`
  of the worker's `blog-views` database (views, views_daily, votes, shares,
  passage_reactions) as a 90-day workflow artifact — the only copy of those
  counters. Needs secrets `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`
  (Account · D1 · Edit). Restore: `wrangler d1 execute blog-views --remote
  --file blog-views.sql` (the dump has `CREATE TABLE` + `INSERT`s).
- `.github/workflows/links.yml` (Mondays, or manual): external links, never
  blocking; opens/updates an issue labelled `dead-links`. Set the repo
  variable `DEAD_LINKS_ISSUE` to an issue number to keep updating one issue.
- `.github/workflows/feedback-queue.yml` (Mondays 09:00 Beijing, or manual with
  `threshold` / `only` / `dry_run`): `tools/feedback-queue.cjs` builds every
  post's 修订简报 with `js/feedback-brief.js` (the module the dashboard uses —
  Node gets a DOM from `linkedom@0.18.13`, installed `--no-save` in the job)
  from worker `GET /feedback` (all posts), GraphQL (the Comments category, every
  discussion with comments — needs `discussions: read`), REST (`划线评论`
  issues + open `待修订` ones) and the live pages, then opens / updates / closes
  **one issue labelled `待修订` per post** (body = the brief, marker
  `<!-- feedback-queue: /slug.html -->`; updated only when the brief changed
  apart from the date; closed with a comment once the score drops under the
  threshold, default 3). Coding agents pick the issue up as-is; `Fixes #N`
  closes it. Local: `DRY_RUN=1 API=http://localhost:8788 GITHUB_TOKEN=$(gh auth
  token) node tools/feedback-queue.cjs` (`ONLY=/slug.html` also prints the brief).

## Layout

- Reading position (`js/reading-position.js`) adds a progress bar and a
  per-post continue-reading prompt; it requires `.post-length` and skips Moments.
- Reading progress (`js/read-progress.js`) listens for `blog:reading` detail
  `{path, p, active}` and stores normalized paths in
  `localStorage["blogReadProgress"]` as `{p, a, t, u?}` (`p` is the max fraction
  rounded to two decimals, `a` is active milliseconds, `t` is the update time,
  and `u: 1` means the reader manually unmarked the post). It tracks only pages
  with `.post-actions .pa-read` outside `.private-post`, and auto-marks at
  `p >= 0.9` once `a >= max(20000, minutes * 60000 * 0.3)`; `minutes` comes
  from `.post-length[data-minutes]` and defaults to 1. Partial markers begin at
  10%; keep `blogRead` and `BlogReadProgress.isRead` unchanged for mindmap.
- Series posts get `series_minutes` from tag-stripped content; the bottom
  `.sb-remaining` line shows unread count and estimated time from `blogRead`.
- Home / Series continuation (`js/continue-series.js`) reads the public-only
  `/series-map.json`; `blogContinueDismiss` stores dismissed series and
  `sessionStorage["blogResume"]` resumes a selected `readpos:` target directly.
- `.sb-complete` in the bottom series box announces when every member is read;
  it links to the next learning-map series, or `/series.html` when there is none.
- Reading settings (`js/reading-settings.js`, `_includes/head.html`) persist
  size, width, font, and focus choices in `localStorage["reading-settings"]`;
  the early head script applies them before styles load. Focus is entered from
  the navbar `.nav-focus-mode` button on post pages; its top-right Aa pill opens
  the same reading-settings panel. The panel's 配色 row chooses light, sepia,
  or dark through `setTheme()`. 恢复默认 resets size, width, font, and paper,
  but not focus; in dark mode it only clears the remembered daytime theme.
  Focus still adds `html.rs-focus-page`, and
  `less/reading-settings.less` scopes its layout changes to that class. Escape
  exits only when the settings panel is closed, focus is outside editable
  fields, and no overlay is open. Focus enters browser fullscreen on
  `documentElement` when supported (Esc is locked via Keyboard Lock in Chrome);
  leaving fullscreen also exits focus mode, and the focus column is capped at
  1800px. After reload or navigation restores focus, the first plain click or
  scroll key re-enters fullscreen. In focus mode, `j` / `k`, `d` / `u`, `gg` /
  `G`, and `h` / `l` navigate, while `?` opens the shortcut card; keys are
  ignored in editable fields, the settings panel, or other overlays, and
  modifier shortcuts and composed input are left alone.
- GitHub-style callouts use `[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]`,
  or `[!CAUTION]` in a blockquote; `_plugins/callouts.rb` converts them and
  `less/callouts.less` defines their styles. **A callout's title must not
  contain inline code** (`> [!NOTE] Java 经验参照：straggler 与 \`CyclicBarrier\``):
  the plugin's `MARKER` captures the title as `([^<\r\n]+)`, so kramdown's
  `<code>` ends it — everything from the first backtick onwards drops into the
  body as a separate paragraph. Write the identifier as plain text in the
  title, or rename the title.
- Colour themes are applied before CSS in `_includes/head.html` and use
  `data-theme="light"|"dark"|"sepia"`; `less/dark.less` and `less/sepia.less`
  hold scoped overrides. Sepia is a light theme, so never set
  `color-scheme: dark` for it.
- Section folding (`js/section-fold.js`) adds accessible per-section h2/h3
  controls on post pages; TOC and anchor navigation reveal folded targets.

- Categories: front matter `category:` is `life` (essays; nav **Life** →
  cards on `/life/` = `life.html`, `[Life]` in the archive) or absent (tech;
  nav **Tech** = the paginated home). `_plugins/home_flow.rb` sets
  `hidden: true` on life + pinned posts so jekyll-paginate leaves them out of
  the home flow without gaps (site.posts / archive / tags / feed still include
  them). No `meta` category any more — docs about the blog are plain posts
  (the two manuals are also linked from the footer). Feed items carry
  `<category>` (`tech` / `life`).
- `/admin/stats.html` + `js/dashboard.js`: author dashboard — 阅读趋势
  (worker `GET /views/daily?days=`, per-day bars from `views_daily`, Beijing
  dates), 文章榜 (`GET /stats/top`: views · 点赞 · 点赞率 · 分享 + comment counts
  via `/stats?paths=` in chunks of 20; click a `th[data-sort]` to sort; TOP 10 by default, `.dash-toggle` expands), 读者划出
  来的句子 (`GET /reactions/top?kind=up|share`), recent comments via GraphQL
  with the giscus session (alias the `comments(last:3)` field — a response key
  named `comments` twice is a GraphQL validation error and looked like a login
  failure), open issues via REST, and 值得翻新的老文章 (`GET /stats/top?limit=500`
  joined with `window.DASH_META` — per-post `[date, updated, source path,
  category]` emitted at build time; tech posts whose `updated`/date is >= 3
  years old, ranked by views × log(age), with 简报 + GitHub 编辑 links; a post
  leaves the list once `updated:` is set); `#dash-funnel` uses build-time
  `window.DASH_SERIES` (published, non-private posts in date order) and
  `GET /stats/top?limit=500` for a rough per-series view funnel; its cumulative
  counts include readers who land mid-series. The dashboard also lists 待修订的文章 above the 修订简报
  picker (worker `GET /feedback` with no path = every post's D1 rows in one
  call, joined with the open `划线评论` / `待修订` issues; a post is listed only
  when it has an open issue — Discussion comments are not fetched for the list,
  only for the brief itself). `#dash-schedule` is gated by `html.author-ok`;
  `_plugins/writing_schedule.rb` parses raw `_posts` with safe YAML because
  future posts are absent from `site.posts`, excludes private/unpublished
  entries, and supplies `DASH_SCHEDULE` with drafts and published series
  counts; `js/writing-schedule.js` exports Node-testable Beijing-date,
  collision, gap and grouping helpers. `sitemap: false`, `noindex: true`
  (`head.html` emits the robots meta for `page.noindex`). Its styles are
  `less/dashboard.less` (`.dash*`). The standalone `_layouts/dashboard.html`
  groups the one-page dashboard into 流量、内容、读者反馈、写作, with six KPIs
  and sticky group navigation; the writing group remains author-only.
- `index.html`: posts with `pinned: true` lead page 1 (badge `.post-pin`) and
  are skipped in the paginated flow. Sidebar (`_layouts/page.html`): HOT TAGS
  is `_includes/tag-cloud.html` (`min=site.featured-condition-size`); `/tags/`
  renders the same include with `min=0` (`id="tag_cloud"`, one size step
  larger). Weight tiers `tag-weight-s/a/b/c/d` by post count, styled
  `.tag-cloud` in `less/extras.less` — pure CSS, the old `tagcloud.js` colour
  interpolation is gone. RECOMMEND renders
  `site.recommends` (`title`/`href`/`desc`) as external links. Styles for these
  live in `less/extras.less`.
- Post layouts: `post` (default, text header), `header-post` (hero image;
  front matter `header-img`, `header-bg-css`, `header-mask`,
  `header-img-credit(-href)`), `keynote` (header is an `iframe` of a slide
  deck sized to the viewport, `navcolor: invert` for light decks; same body
  as the others — catalog, pager, related, comments; demo post
  `keynote-layout-demo`). `redirect_from:` works
  (jekyll-redirect-from). `tools/new-post.py` scaffolds a post/draft.
- Author-only posts use `visibility: private`: the high-priority
  `_plugins/private_posts.rb` hook removes them from `site.posts` before its
  browse/search consumers, sets `sitemap: false` and `noindex: true`, and
  keeps them renderable at their original URL in a separate collection.
  The `<html>` gate is set before styles load; `js/share.js` reveals the page
  only after `blog:viewer` confirms `site.github_username`. `previous_doc` /
  `next_doc` safely skip removed posts, but Jekyll still writes the HTML:
  source and deployed markup remain public, so this is not secrecy.
  `author-ok` is resolved site-wide and restored from `localStorage.blogAuthor`;
  `.nav-private` exposes the gated, noindex `/private/` index to the author.
- Related posts (`_includes/related-posts.html`, "YOU MIGHT ALSO LIKE") come
  from `_plugins/related_posts.rb` (`:site, :post_read`), which fills
  `post.data['related']`: shared tags weighted by rarity (IDF), normalised by
  both posts' tag counts; own-series members excluded (they have the pager +
  series TOC), max one post per other series, same category only, ties to the
  newer post, topped up with newest same-category posts when fewer than
  `related_posts_threshold` share a tag. Each entry carries `shared_tags`
  (rarest first) and the include prints up to three as the reason. This is
  why every post needs tags — an untagged post is never recommended.
- Backlinks ("LINKED FROM") are computed by `_plugins/backlinks.rb`
  (`:site, :post_read`) from raw Markdown links to published posts, excluding
  fenced and inline code, resolving `redirect_from` aliases, and using
  `_plugins/wikilinks.rb` for Bear-style title/slug and heading links; that
  plugin preserves code/math spans and handles both public and private posts.
  The three post layouts render newest-first `post.data['backlinks']` via
  `_includes/backlinks.html` (eight shown, the rest folded).
- `_plugins/highlights.rb` rewrites post and private-post `==文字==` spans to
  `<mark class="md-hl">` after wikilinks, preserving code and math spans. Run
  `ruby tools/highlights.test.rb` for its Minitest coverage.
- `_includes/post-stale.html` (all three post layouts, first thing in the
  post column): 「本文写于 / 最后更新于 N 年前，部分内容可能已经过时」 when
  `updated` (else `date`) is >= 3 full years before `site.time` — the daily
  deploy keeps the number current. Skipped for `category: life` and for
  `stale: false`. Styled `.post-stale` in `less/extras.less`; stripped from
  the WeChat export.
- `tools/audit.py` (= `npm run audit`): the *soft* content report `check.sh`
  does not block on — untagged posts, single-use / case-variant tags, missing
  subtitle, duplicate titles, stale drafts, non-WebP or > 300 KB content
  images, bare `http://` links, and posts with a substantive edit (>= 20 lines
  in a commit touching < 10 posts, i.e. not a mechanical sweep) in the last
  30 days without a matching `updated:`. Read-only; `--limit`, `--days`.
- Site search (`_includes/search-overlay.html` + `js/search.js`, index from
  `_plugins/search_index.rb` at `:site, :post_render`): `/search/meta.json`
  (one `[url, title, date, tags]` per post, 68 KB), `/search/idx/<0..255>.json`
  (inverted index, key → id deltas, ~8 KB gzipped each) and
  `/search/doc/<slug>.txt` (body text, then `\u001e<basename>\u001f<image text>`
  records); image result links use `#img=<basename>` (`js/figures.js`). Keys: ASCII words
  `[a-z0-9_]+` (whole-word, = JS `\b`), `~part` for the `_`-separated parts of
  identifiers, every CJK char and every CJK bigram. The client ANDs a term's
  keys, fetches only those buckets, ranks by title hits (+20 whole query, +6
  per term; ties → newer), then fetches the text of the 10 posts it shows for
  snippet / highlight and re-checks the real match there (3+ char CJK terms
  and punctuated ASCII are bigram/word approximations, shown as 「约 N 篇」).
  Result set / order / snippets were verified identical to the old
  all-in-memory search over 27 zh/en queries. `bucketOf` in JS and
  `SearchIndex.bucket_of` in Ruby must stay in sync. **Pagefind was tried and
  rejected** (2026-09-16): word-based segmentation is wrong for CJK substring
  search (参数服务器 → 148 hits via 参数 + 服务器; 一致性哈希 missed 6 of 7).
  The same generator emits `/search/preview.json` (post title/date/summary/
  series only, no moments); `js/link-preview.js` lazily loads it for internal
  article links and shares `InlinePopover`. Search opens with ⌘K / Ctrl+K or
  `/` (except when typing in an editable field); the nav title lists the keys.
- Heading anchors: `js/toc.js` appends an empty `a.heading-anchor` to every
  heading in `.post-container` (glyph via CSS in `less/extras.less`, so the
  heading's textContent — what highlight comments anchor to — is unchanged);
  click copies the section URL via `window.BlogCopy` (exported by
  `js/code-copy.js`, same focus/secure-context fallback) and scrolls with the
  navbar offset. Removed from the WeChat export. This replaced the theme's
  AnchorJS (cdnjs, `anchorjs: true` in `_config.yml`) — for a week both ran
  and every heading had two `#`s; do not bring AnchorJS back.
- OUTLINE under 1200px: Bootstrap's `visible-lg-block` (and the theme's
  `side-catalog.less`) drop the catalog column below `lg`; since 2026-09-30 the
  「‹‹ OUTLINE」 tab (`.outline-reopen`, icon-only at the bottom edge on phones)
  stays and opens the same column as a drawer over the article
  (`body.outline-open`, styles at the end of `less/theme-overrides.less`,
  `.outline-backdrop` div created by `toc.js`); ✕, a heading, the backdrop
  and Esc close it. ≥ 1200px is unchanged (sticky column, ✕ = collapse →
  tab reopens). `toc.js` builds the list at every width, so the drawer is
  CSS plus a `matchMedia` branch in `initCollapse`.
- `<head>` load order (`_includes/head.html`): `bootstrap`, `argan-blog`,
  `github-markdown` are blocking (they set layout / body typography);
  `syntax.css` and the Font Awesome subset are colours and glyphs only and load
  via `media="print" onload="this.media='all'"` (+ `<noscript>` fallback).
  `js/search.js` is `defer` — `search-overlay.html` waits for
  `DOMContentLoaded` before touching `BLOG_SEARCH`. CDN URLs are explicit
  `https://` (protocol-relative ones showed up as mixed content in local
  audits). `/tags/` lists ~1400 entries: keep its per-entry markup lean and
  free of HTML comments (it used to be 1.2 MB).
- Colours: the brand teal is `@brand-primary: #00788f` (was `#0085a1`, 4.31:1
  on white — just under WCAG AA 4.5; the same hex is repeated as a literal in
  `less/dashboard.less`, `less/theme-overrides.less`, `archive.html`,
  `slides.html`, `_layouts/slides.html`, `_includes/search-overlay.html`,
  `js/wechat-export.js`, so grep before changing it again). Muted text is
  `#6a6a6a` (`@gray`, `.text-muted`) / `#59636e` (GitHub-style, `@annot-faint`);
  nothing lighter on white — Lighthouse contrast is at 0 failures.
- `_posts/` — blog posts, `layout: post`, permalink `/:title.html`
- `slides/` — reveal.js decks, `layout: slides` (or set in front matter),
  URL `/slides/:name.html`, indexed by `slides.html` (`/slides/`)
  Decks are pages, so Jekyll itself takes no date from their filename and
  never holds a future-dated page back; `_plugins/slides_date.rb` (`:site,
  :post_read` hook) gives them the post convention on both counts: it fills
  `page.date` from a `YYYY-MM-DD-` filename prefix when front matter has no
  `date:`, and drops a deck dated after `site.time` from a build without
  `--future` (the deploy has none, so the deck goes live on its date with the
  daily rebuild; `npm run check` builds `--future`, so it still gets checked),
  also removing that series' `slides:` link from `site.data.series` for the
  build so series-nav / series-deck / the /series/ tree never link to a page
  that is not built. **A series deck is dated the same day as the series'
  系列总结与通关自测 post and sorts after it**: filename prefix = the recap's
  day, `date: YYYY-MM-DD 23:30:00 +0800` (the recap is `20:00:00`, the posts
  of a series starting the same day go up to `23:00:00`; the explicit offset
  matters — Psych reads a zone-less `date:` as UTC, which Jekyll corrects for
  posts but not for pages). The 2026-10-01 sweep moved 29 decks that had
  been dated by writing day and so showed up before their series.
  `archive.html` still parks a deck with no date at all under a 未注明日期
  bucket at the bottom (it used to float to the top with an empty year). Posts never need `date:` (only to order several posts
  on the same day).
  Archive year/series/tag filters use array state (`years`, `series`, `tags`); URL values are comma-separated, OR within a filter and AND across filters. Selected values also render as removable chips (`.archive-multi-chip`) in the `.archive-active-filters` row under the selects; the toggles stay single-line (names, or `N 项` when they don't fit).
- `_includes/rich-content.html` — Mermaid (11.17.2) + KaTeX (0.18.7, only the
  public `.katex` / `.katex-display` classes are referenced from our code, so
  0.18's internal class prefixing did not matter) loaders, shared by
  `_includes/head.html` and `_layouts/slides.html`. Both renderers are lazy:
  they only fetch their bundle if the page actually contains a diagram/formula,
  and they only look inside `.post-container`, `.reveal .slides`,
  `.side-catalog` and `.deck-thumbs` (the slide landing page's miniature
  rail, so thumbnails show rendered formulas / diagrams instead of source).
  **Math in Mermaid labels**: write `$$…$$` inside a quoted label
  (`A["算力 $$C = 6ND$$"]`), like math in prose. The loader never hands `$$`
  to Mermaid: Mermaid 11 bundles KaTeX 0.16, whose unprefixed classes
  (`sizing reset-size6`) the 0.18 stylesheet does not match (superscripts
  stay full size), and its math path turns `<br/>` into a collapsed `\n`
  inside a `nowrap` flex div that also eats the spaces around a formula.
  Pre-rendering KaTeX HTML into the label does not work either: Mermaid's
  DOMPurify drops the inline `<svg>` KaTeX draws `\sqrt` with. Instead
  `mathPlaceholders()` loads the page's KaTeX 0.18.7, renders every formula
  off-screen at the label font size, waits for `document.fonts.ready` (the
  faces a formula needs — `KaTeX_Size2` for `\left( \right)` — load only
  once used; measuring before that clipped a trailing `V`), measures it as an
  `inline-block` (an inline span is one text line tall whatever the fraction)
  and swaps it for an empty `span.mm-math` of that size + 2px each side for
  italic overhang (the sanitizer keeps class / style / data-*). Mermaid lays
  out around it, `fillMath()` then `katex.render()`s into the span.
  `data-mermaid-source` keeps the `$$`. **sequenceDiagram** messages are SVG
  text (a placeholder span or `<sub>` would print as markup), so the loader
  (`isFlowchart()`) leaves their `$$…$$` to Mermaid, which renders such a
  message as HTML + MathML (browser math font, not KaTeX; real sub- /
  superscripts, `<br/>` kept); `keepMathSpaces()` moves the spaces around a
  formula inside it as `\ `, because the flex label drops them, and
  `less/theme-overrides.less` resets those HTML messages to font-weight 400
  (they inherited the body's 450 and looked bold next to the SVG text).
  Exports: `WechatExport.mermaidToPng`
  (公众号 / 富文本 / Word) re-renders with `htmlLabels: false`, so it first
  runs `texToText()` — `$$N_{\text{opt}}(C)$$` → `Nₒₚₜ(C)`,
  `\sqrt{d_k}` → `√dₖ`, `\hat x` → `x̂`, TeX math spacing — and never shows
  TeX source; the HTML export clones the live SVG and keeps the KaTeX.
  **Node titles** (2026-11-12, 「方框中的标题和下面的内容区别度太低」): a
  multi-line flowchart box opens with its title written as
  `A["<b>标题</b><br/>内容…"]`; `nodeTitles()` turns that leading
  `<b>…</b><br/>` into `span.mmd-title` (bold 700, 1.1em, block with 5px
  below — `less/theme-overrides.less`), and a formula inside a title is
  measured at 1.1em too. **A parenthetical that belongs to the title line
  goes inside the `<b>`**: `A["<b>标题（第七章）</b><br/>…"]`, not
  `A["<b>标题</b>（第七章）<br/>…"]` — `TITLE_RE` requires `</b>` to be
  followed directly by `<br/>`, so the second form matches nothing and the
  whole first line renders as plain body text (46 such boxes across 13 files
  were moved on 2026-11-24). It is also inconsistent on its own terms: the
  line reads 「标题（第七章）」 but only the part before the bracket is bold.
  A first line that is `<b>名字</b>：一句说明` is *not* a title (the bold is
  inline emphasis) — leave those as they are. KaTeX in diagrams is 1.05em (`.mermaid .katex`,
  `.mm-probe .katex` for the measuring box), not KaTeX's 1.21em, which made
  formulas look bigger than the title. The 2026-11-12 sweep marked ~1,950
  first lines in 205 posts; it left plain the first lines that are not a
  title — longer than ~14 CJK chars, a mid-sentence break (ends in `，、；`
  or the next line starts with 且 / 或 / 并 …), code / trace steps with `=`,
  parallel lines (`× W_Q` / `× W_K`), decision `{}` diamonds — keep those
  plain in new diagrams too. Single-line boxes have no title. The
  SVG-text export (`mermaidToSvg`: 公众号 / 富文本 / Word / 下载 SVG) drops
  `<b>` and other inline tags — Mermaid prints them literally there; the
  HTML export clones the live SVG and keeps the styled title.
  **Node lists**: body lines that all start with `• ` or `1. `
  (`A["<b>Scheduler.schedule()</b><br/>1. 计算 remaining tokens<br/>2. 分配
  Token Budget"]`) become `span.mmd-list` / `.mmd-li` — left-aligned, hanging
  indent, line-height 1.4. Write a box's steps / fields that way instead of
  centred lines. A box may also open with plain lines and end with a run of
  list lines — formulas first, then the notes on them
  (`A["<b>② attention</b><br/>$$a = …$$<br/>• K、V：…<br/>• 无参数"]`):
  the plain lines stay centred and the list becomes
  `span.mmd-list.mmd-note`, left-aligned and one size down (0.9em; a formula
  inside it is measured at 0.9em too) — author, 2026-11-16, on 数学 01's
  attention box: 「先写公式，再说明」「说明文字缩小一号左对齐，以无序列表的形式」. Gotchas met on 2026-11-12: a subgraph with no edge to the
  outside is laid out on its own and Mermaid flips its direction (TB → LR),
  so give every such container `direction TB` / `LR` explicitly; class names
  used by the loader must not collide with other site CSS (`.mm-title`
  belonged to the mindmap, hence `mmd-`).
- `_includes/analytics.html` — GA4 gtag (`ga_track_id: G-…`; the old
  `analytics.js` + `UA-` id only kept working through Google's UA→GA4
  "connected site tag" forwarding) + Baidu Tongji, shared by `footer.html` and
  `_layouts/slides.html`
- `_includes/seo.html` — Open Graph / Twitter Card / JSON-LD (`BlogPosting` for
  the three post layouts, `WebSite` elsewhere), included from `head.html`.
  Description priority: `page.description` > `page.subtitle` > excerpt.
  `og:image` = `page.header-img` or `site.header-img`.
- `_includes/post-license.html` — license notice after the body (all three post
  layouts); text from `_config.yml` `license: {name, url, note}` (CC BY 4.0;
  `%url%` in `note` = the article's link — Liquid can't take `{url}` inside
  `{{ }}`), a post can set `license: false` or its own map. Excluded from the WeChat export.
- Sidebar readability overrides (darker text, bigger/bolder section titles,
  RECOMMEND title/desc contrast; the theme's `<hr>` rhythm is kept) live at the
  end of `less/extras.less`, not in `sidebar.less`. Footer: RSS + GitHub Star (count via anonymous REST, cached
  a day in localStorage); no article links there.
- `_includes/post-meta.html` — the "Posted by … | date (· 更新于) | 约 N 分钟 ·
  X.Xk 字 | N 次阅读" line under the title, shared by the three post layouts.
  Reading time = HTML-stripped body without `<pre>` blocks / 450 chars per
  minute. Optional front matter: `updated: YYYY-MM-DD` (also feeds
  `dateModified` / `article:modified_time`), `description:` (SEO text).
- Post layouts pipe `content` through `replace: '<img src=', '<img
  loading="lazy" decoding="async" src='` — every content image is lazy.
  `js/diagram-zoom.js` is the zoom/pan lightbox for Mermaid diagrams *and*
  content images (>= 200 px natural width, not inside `<a>`), exposed as
  `window.DiagramZoom.open(el)` and opened **only** from the 放大 button
  `js/figures.js` puts in each figure's `.fig-tools` strip — not by clicking the
  picture (a drag that selected a caption ended in a click that opened the
  lightbox over the 划线 toolbar), and no `zoom-in` cursor.
- **No jQuery / Bootstrap JS.** `footer.html` loads one bundle,
  `js/blog.min.js` (`npm run js` = `tools/build-js.sh`, uglify-js; the source
  list and order live in that script — `figures.js` must precede
  `annotations.js`). In it: `js/argan-blog.js` does the theme bits in plain
  DOM (wrap tables in `.table-responsive` + `.table`, wrap YouTube/Vimeo
  iframes, navbar hide-on-scroll-down `.is-fixed/.is-visible`, `.side-catalog.fixed`),
  then toc, diagram-zoom, code-copy, code-tabs, figures, code-tokens,
  inline-popups, vendor/approx-string-match, annotations, share. Still
  separate: `js/search.js` (head, every page), `js/wechat-export.js` (lazy, author
  only), `js/dashboard.js` + `js/feedback-brief.js` (`/admin/`). The mobile
  navbar toggle is inline in `nav.html`. FastClick and the
  `data-toggle="tooltip"` pager attributes are dead. **Bootstrap 3 CSS stays**
  (`css/bootstrap.min.css`; grid, navbar, tables, `.embed-responsive`,
  `.visible-*/.hidden-*` are all in use) — don't swap in Bootstrap 5.
- Local CSS/JS in `head.html` / `footer.html` carry `?v=<asset_v>` (the first
  10 hex digits of each file's MD5) for content-based cache busting; changing
  an asset changes its URL. Font Awesome 4.7 is a self-hosted **subset**:
  `tools/fa-subset.py` scans templates/js/posts/less for `fa-*` classes and
  `content:"\fXXX"` glyphs and writes `css/font-awesome.min.css` +
  `fonts/fontawesome-webfont.woff2` (~20 KB, vs 77 KB full) from the full
  copies in `tools/fa/`. ~150 common icons are always included (`ALWAYS` in
  the script) so new posts rarely need anything; CI runs `--check` and fails
  with the missing icon names if they do — then run the script (needs
  `pip install fonttools brotli`).
- Offline reading: root `sw.js` uses network-first for HTML and other same-origin
  assets, cache-first only for fingerprinted CSS/JS and versioned KaTeX/Mermaid
  CDN files; `asset_v` hashes local files, and pages with a robots `noindex`
  meta tag are not cached. Set `service-worker: false` in `_config.yml` and
  open a page to unregister only the root scope, clear `blog-*` plus legacy
  caches, and refresh once if the current page is controlled by the root worker;
  `/moments/sw.js` and `moments-post-*` are left alone.
  Cross-origin CDN requests in CORS mode must ignore cached opaque responses
  and fetch a readable response instead.
  Explicit article copies live in `blog-saved-v1`, are managed by
  `js/offline-save.js`, and are listed in the saved-cache manifest.
- `_includes/comments.html` — comment section (GitHub Discussions), used by
  `_layouts/post.html`, `header-post.html` and `keynote.html`. It is an empty
  `section.comment > .annotation-comments` shell with data attributes; the
  list and editor are rendered by `js/annotations.js` (same code as the
  highlight comments, see below). Repo/category IDs live in the `giscus:`
  block of `_config.yml` (the giscus GitHub App is still the login broker and
  the thread mapping is giscus-compatible: one discussion per `page.url`, so
  renaming a permalink orphans its comments). No giscus iframe is loaded any
  more — it could not be given edit/delete/toolbar/issue controls. Disqus was
  removed even earlier: blocked in mainland China and it injected VigLink
  affiliate links (`a.vglnk`) into article text.
- `js/annotations.js` — comments, reader highlight comments ("划线评论"), likes /
  votes and page views, see below.
- `_includes/post-actions.html` + `js/share.js` (+ `less/share.less`) — action bar
  「这篇对你有用？ ♥ 点赞 N · 分享 · [复制为公众号格式] · [导出] ·
  [编辑文章]」, a
  bordered card **right under the article body** (first thing after
  `<!-- /article -->`, before the series TOC / license / pager). It sat above
  `comments.html` until 2026-09-27; a reader said the buttons were 「不是很明显，
  不容易看到」 (the GitHub edit link appears only for the author on the
  post-like layouts that include this bar). `slides.html` has its own direct
  「编辑幻灯片」 link because it has no comments/action bar. **「点赞」 is
  anonymous**: worker `GET/POST /votes` keeps
  `votes(path, up, down)` in D1 (only `up` is used now — no downvote), the
  browser remembers its choice in `localStorage["vote:<path>"]` and sends the
  transition `{path, dir, prev}`; localhost never posts. No GitHub login (the
  old discussion-THUMBS_UP 「点赞」 is gone; comment votes stay reactions).
  Counters are one `.post-stats` **text strip** (`data-path`): 阅读 · 点赞 ·
  评论 · 分享, each rendered as a text label followed by its count. `share.js` paints it
  (`paintStrip`, partial patches merged per element). On the post page the
  strip sits in the header meta line (`post-meta.html`): 点赞 + 分享 come from
  `GET /votes`, views / comment count from `annotations.js`, which dispatches
  `blog:stats` (`{views}` / `{comments}`) from `renderLikeBar`. List pages
  (`index.html`, `life.html`) have **no buttons**, only the strip per post,
  filled from one `GET /stats?paths=…` (views + votes + shares from D1,
  comments / discussion id from the giscus API, 120 s edge cache). Every
  completed share (system sheet resolved, Weibo/X/LinkedIn opened, QR shown,
  link copied) is one `POST /shares {path}` → D1 `shares(path, count)`;
  localhost never posts. annotations.js runs `takeSessionFromUrl()` and exposes
  `BlogAnnotations.core` (`api`, `graphql`, `getSession`, `login`,
  `ensureToken`) even on non-post pages. 「分享」 opens a
  single body-level `.pa-share-pop` menu: Web Share API (only when supported),
  Weibo / X / LinkedIn intent URLs built in JS, WeChat QR
  (`js/vendor/qrcode.min.js`, qrcode-generator 1.4.4 MIT, lazy-loaded), copy
  link. 「生成图片」 is available to passage and Moments shares, not article-level
  shares. No third-party script. Gotcha: `.pa-sp-item { display: flex }`
  overrides the global `[hidden]`; keep `&[hidden] { display: none; }` nested
  in its `less/share.less` rule. The author-only 「复制为公众号格式」 button is
  shown when the GitHub viewer equals `site.github_username`: annotations.js
  dispatches `blog:viewer` (detail = viewer or null on logout) from
  `onViewerKnown()` / `logout()` and exposes `BlogAnnotations.viewer()`.
  Clicking lazy-loads `js/wechat-export.js`, which clones `.post-container`,
  strips chrome (series nav/TOC, pager, related, comments, highlights, copy
  buttons), inlines styles per tag (Rouge token colours read from the live DOM
  via getComputedStyle), turns external links / footnotes / inline tips into a
  numbered 「参考与脚注」 list (WeChat strips links), replaces KaTeX with
  codecogs images (Zhihu: `zhihu.com/equation`, `target: 'zhihu'`), re-renders
  Mermaid with `htmlLabels:false` (foreignObject taints the canvas) into PNG
  data URLs, converts same-origin `.webp` to JPEG data URLs (<= 1280 px), and
  writes `text/html` + `text/plain` via `ClipboardItem` (contenteditable +
  execCommand fallback). Relative URLs resolve against the canonical page URL,
  not localhost. Whether the WeChat editor accepts base64 images on paste is
  only verified by pasting.
  The author-only `.pa-download` 「导出」 button opens a lazy body-level
  `.pa-share-pop.pa-export-pop` menu with 「存为 PDF」, 「复制为公众号格式」,
  「HTML」, 「复制 Markdown」, 「复制富文本（带图片）」, 「下载 Markdown」,
  「下载 Markdown 压缩包」 and 「下载 Word（.docx）」. Markdown copy strips front matter, adds the
  title/subtitle, absolutizes root-relative body URLs, and writes only
  `text/plain`, keeping formulas in their source `\(...\)` / `\[...\]` syntax.
  Rich copy writes HTML with embedded images and formula PNGs, plus readable
  `text/plain`. Markdown download keeps the front matter and absolute URLs; the
  ZIP uses the same title/subtitle header, bundles one `.md` plus `images/` with
  relative image paths, and keeps formulas in their source syntax.
  Word export converts the rich HTML to OOXML and embeds images and formula
  PNGs for importing into Word.
  The PDF action temporarily sets the light theme and `html.print-export`,
  calls `window.print()`, then restores the previous state on `afterprint`;
  Markdown is fetched from GitHub; download keeps the source filename and
  front matter, and the ZIP uses the source basename for its `.zip` name.
  Both author menus are hidden unless
  `blog:viewer` matches `site.github_username`; opening one closes the other.

## Comments & highlight comments (js/annotations.js)

User-facing wording is always 评论 (划线评论 for passage-level ones, 回复 for
replies) — never 标注 / 批注. "annotation" survives only in identifiers, file
names and the W3C selector terminology.

Two manuals only: reader-facing `_posts/2026-08-03-a-letter-to-readers.md`
(《致读者的一封信》, `/a-letter-to-readers.html`: what the features are and
how to use them, casual tone, FAQ — no implementation detail) and the
maintainer memo `_posts/2026-09-09-blog-memo.md` (《博客备忘录》,
`/blog-memo.html`: hosting, config, writing conventions incl. live footnote /
tips examples, CI, ops, FAQ and a Releases log — bump it when shipping a
feature). Old URLs `highlight-annotations-demo`, `blog-user-manual`,
`popup-footnotes-and-inline-tips-demo` redirect via `jekyll-redirect-from`.
Keep both up to date when features change.

One data model, two views. `allComments` holds every top-level comment of
the post's discussion (`parseComment`); `comments` is what this reader may
see (`visibleComments`); those whose body starts with the quote header get
`selector`/`noteHTML` and are the `annotations` highlighted in the article.
`syncViews()` re-filters and re-renders both the highlights/panel
(`applyHighlights`) and the bottom section (`renderCommentSection`) after
every mutation. **The author's own top-level comments are private working
notes** (2026-09-30: 「我自己提的评论只用于让 AI 完善文章，属于过程态，只有我自己
可以看到」): `isAuthorNote` = `authorAssociation === 'OWNER'` or login ==
`site.github_username`; they (with their replies) are dropped from `comments`
unless `isOwner()`, so highlights, 💬 marks, counts, 最受关注的段落 and the
bottom list never show them to readers; `refilterComments()` re-syncs on
login / logout. The author's *replies* under readers' comments stay public.
The worker's `GET /stats` subtracts them the same way (`publicCommentCount`,
by `authorAssociation`), so list badges match. It is page-level hiding only —
the comments remain in the public GitHub Discussion; the dashboard / 修订简报 /
feedback-queue read them on purpose (they are the AI's revision input). `commentEl` and `renderEditor` are shared, so plain comments
and passage notes have identical reply / edit / delete / 「同时提交 Issue」
controls.

The shared editor accepts pasted, dropped, or picked screenshots only after
GitHub login. It compresses still images to at most 1600 px and 3 MB, then
uploads them through `POST /comments/images` to the Worker’s R2
`comments/YYYY/MM/` prefix. GitHub rewrites rendered image URLs to camo; the
sanitizer restores the canonical Worker `/media/` URL for these images. Images
uploaded from an unposted draft remain in R2 as orphans.
The scissors beside the shared editor's image button and article-level `⌥S`
use `captureScreenshot()` / `getDisplayMedia`; figure, Mermaid, table and code
scissors pass both their caption target and block to `captureBlock()`. The
browser asks which surface to share, with the current tab preferred. Capture
reads window and screen geometry before opening the browser prompt and refreshes
it after the frame is ready, because Chrome's sharing infobar can shrink the
viewport. `captureBlock()` refits its presenter on `resize` until the frame is
drawn.
`viewportRectFor(surface, frameWidth, frameHeight, metrics)` returns
the whole frame for `browser` or an unknown surface; for `window` and `monitor`
it maps the browser's inner viewport into captured-frame pixels, clamps it to
the frame, and falls back to the whole frame if less than half remains or a
dimension is under 50 px. The returned `shot.viewportRect` is passed as
`openCropOverlay(canvas, { initialSelection: viewportRect })` and is also used
by `screenshotAnchorElement` to map the crop centre back to page coordinates.

`captureBlock(blockEl, opts)` uses that same system-capture path, not DOM
rendering. Before the browser prompt it presents a clone in a full-viewport
`.ap-block-present` layer, inside a `.post-container` wrapper and the block's
article ancestors so article styles remain active. It hides figure/table/code
tools, removes HTML ids, and namespaces SVG ids while updating internal
references. Raster images may scale up only to their natural pixel width;
SVG, tables and code scale up to 3×, with 48 px viewport padding. Width may
scale down to 0.75× when necessary; taller blocks otherwise stay at 1× and
start at the top. Its visible bounds plus 12 px are clamped and mapped through
`viewportRect` as the crop candidate. The presenter is removed immediately
after drawing the captured frame and on prompt cancellation, restoring scroll.
Figure/table/code scissors anchor comments to the caption/header target while
capturing the whole block; article-level `⌥S` remains the page-position path.

When `initialSelection` is provided, the overlay shows it as a candidate with
the outside mask, a 2 px `#07C160` border, and a live size label, but no handles
or toolbar. A single click inside commits it; the first click of a double-click
commits it and the subsequent `dblclick` completes that same rectangle. Enter
also completes the candidate. A drag of at least 4 px anywhere starts a new
selection; clicking or double-clicking outside the candidate does nothing.
Escape cancels, and ⌘/Ctrl+Z is a no-op while the candidate is uncommitted.
Without `initialSelection`, the image starts fully dimmed with no selection;
drag to select, and Enter has no effect. After committing, readers can move or
resize the selection, start another selection outside it, and add red boxes,
arrows, or text. Markup stays in natural screenshot pixels as the selection changes.
The live size label and icon toolbar follow a committed selection; double-click
or Enter completes, Escape cancels, and ⌘/Ctrl+Z undoes markup. The editor
still uploads a completed PNG through the existing compression path. The
toolbar's 分享 action resolves the same crop plus markup with `action: 'share'`;
callers show it only when `BlogShare` and `BlogPassageCard` are available, then
call `BlogShare.showImage(cardFn, filename)` without inserting or uploading a
comment image. `BlogPassageCard.renderScreenshot({ image, title, url })`
creates the share card, reusing the passage-card footer renderer; `showImage`
counts one article share through the existing `.post-actions` share context.
Unsupported browsers hide the screenshot entry points.

`sharePassage` recognises matching figure/Mermaid, table, and code-header
captions (normalised whitespace; untitled blocks use `.fig-no`). When supported,
their generated passage image captures the whole block and passes the crop to
`renderScreenshot` with the already-computed passage URL and filename. `showCard`
waits for that promise before showing its image overlay; null/AbortError
cancellation is quiet and does not count a share.

`startScreenshotComment(targetEl, blockEl)` checks GitHub login before
capture; a button target anchors the comment to that target while an optional
block selects `captureBlock`, otherwise it accepts a crop centre
inside `viewportRect` when its aspect ratio matches the page viewport within
0.03. The centre and crop bounds are mapped through `viewportRect` before
`elementFromPoint` lookup. It anchors to figure / Mermaid captions, table
captions or header rows, code titles, headings, or the first sentence (at most
60 characters) of a prose block; if no anchor is reliable, the image goes to
the bottom comment editor with a toast.

The bottom section (`.annotation-comments`): header bar
(`renderLikeBar`: count + GitHub link; it also paints the `.post-actions` bar above the section), `.ac-group` per top-level comment with its replies, inline reply
editor (`openInlineReply`), and a persistent editor (`.ac-editor`,
`clearOnSubmit`, draft in `sessionStorage`). Plain comments filed with an
issue start with `<sub>[⚑ Issue #N](url)</sub>` (recognised by
`parseBodyHeader`). Soft-deleted comments (GitHub keeps a comment that has
replies, `deletedAt` set) render as 「此评论已删除」 with their replies.

Code-review / WeChat-reading style, no hover popups. Readers select text in
`.post-container` → floating toolbar (`点赞` / `评论` / `复制` / `搜一搜` / `分享`) → an **in-flow editor
panel** is inserted right after the paragraph (取消 / 提交评论 bottom-right).
The note is posted as a **normal comment** of the post's giscus Discussion:

```markdown
> quoted passage
>
> <sub>[§ 原文位置](https://arganzheng.life/<slug>.html#annot-<fnv1a of quote>)</sub>

note (Markdown)
```

Further notes on the *same passage* are either new top-level comments with the
same quote (grouped into one thread by identical anchor range; the panel's
editor defaults to this) or replies to a specific comment
(`addDiscussionComment` with `replyToId`, via each comment's 「回复」 button).
When a selection lies inside an existing annotation's range the toolbar's
「评论」 opens that passage's thread instead of a new editor, so a passage has
exactly one thread on GitHub too. The editor has a small Markdown toolbar
(`applyFormat`) and its submit button is disabled while empty.

- **「同时提交 Issue」** (checkbox next to the buttons, passage-level notes only,
  shown when `_config.yml` `annotations.issues: true`): code-review style
  "this needs fixing". The worker's `POST /issues` files a GitHub Issue
  (label `划线评论`) *first*, then the comment is posted with
  `· [⚑ Issue #N](url)` appended inside the `<sub>` line; `parseComment` reads
  that link back and the panel shows the note with a red flag badge and left
  stripe (`.has-issue`). The reader's giscus token cannot open issues (the
  giscus GitHub App only has the Discussions permission), so the worker acts
  as *our own* GitHub App (Issues: write, installed on the repo): it signs an
  RS256 JWT with `GITHUB_APP_PRIVATE_KEY` (secret; PKCS#1 or PKCS#8 PEM) for
  `GITHUB_APP_ID` (var), exchanges it for a cached 1 h installation token,
  verifies the reader via `GET /user` with *their* token and credits them in
  the issue body. No expiring credentials. Without the key the route returns
  501 and the client hides the checkbox. Setup steps: worker README.
- **Own comments** (author login == `viewer.login`) get 编辑 / 删除 in the
  meta row. Edit fetches the raw body (`node(id){ body }`), strips the quote
  header for top-level notes (`stripQuoteHeader`), reuses `renderEditor` with
  `inline: true` inside the comment, and saves with `updateDiscussionComment`
  re-wrapping via `buildCommentBody` (selector + issue link preserved).
  Delete = `deleteDiscussionComment` after `confirm`; state is patched locally
  and `applyHighlights()` re-renders/closes the panel. GitHub does *not*
  cascade: a top-level comment with replies is soft-deleted (`deletedAt` set,
  replies kept, shown as "This comment was deleted" on GitHub and in giscus);
  `parseComment` skips `deletedAt` comments, so such a thread vanishes from
  the article on reload — the confirm text says so. The thread re-renders
  once the viewer query returns so the buttons appear on first open.
- **Comment votes** are plain GitHub reactions, no own storage (the article-level
  「点赞」 is the anonymous worker counter described above): each comment's ▲ score ▼
  (`.ap-vote`, in the meta row) is `THUMBS_UP` / `THUMBS_DOWN` on that
  comment (`toggleVote`, optimistic, switching sides removes the other
  reaction first; `addReaction` / `removeReaction`). `parseVotes` reads both
  giscus' `{THUMBS_UP:{count,viewerHasReacted}}` and GraphQL
  `reactionGroups`. The relay's payload is anonymous, so `loadViewerReactions`
  re-queries the discussion with the reader's token once the viewer is known
  and patches `votes.mine` / `likes.mine` in place (`updateVoteEls`). GitHub's
  native discussion-comment `upvote` is deliberately not used (top-level only,
  no downvote). Don't re-add the giscus iframe for reactions.
- **Passage 赞** (`react`, `reactions` map, toolbar button
  `.annotation-tb-up`, panel row `.ap-react`): anonymous counters, no
  login, like the article 「点赞」. Worker `GET/POST /reactions` uses
  `passage_reactions(path, hash, quote, up, share, section, pinned)` in D1; legacy
  columns remain unused. 「存疑」 was removed 2026-10-10; legacy D1
  `doubt` / `reasons` / `resolved_*` columns are unused. `hash` =
  `annotHash(exact)` (the `#annot-<hash>` id), `quote` lets `applyHighlights`
  anchor and underline a passage nobody commented on (mark ids `r:<hash>`,
  same `mark.annotation-hl`; `.has-issue` = red solid line on a faint red wash + ⚑ in the marker, when a live note there
  has an *open* GitHub Issue — `passageIssues(p)`). One reader's
  choices live in `localStorage["react:<path>:<hash>:<kind>"]`. The unit of
  everything passage-level is `passages()` / `passageFor(ids)` (`{ ids, list,
  hash, exact, reaction, marks }`): markers (`markerHtml`: 💬 · 👍),
  `openThread`, `passageContaining(offsets)` (a selection inside an
  underlined passage joins it — comment or reaction), `renderHotPassages`.
  The toolbar's 评论 button is relabelled per selection (`updateCommentButton`):
  「编辑评论」 when the viewer's own note is on that passage (click =
  `editMyComment`: open the thread and start `startEdit` on it — re-selecting
  your own quote means "fix my note", not "add a second one"), 「加入讨论」
  when others' notes are, plain 「评论」 otherwise. Posting, replying or saving
  an edit *in the panel* closes it (`closePanel`; the flash + toast confirm);
  the bottom comment section's editors stay put. 搜一搜 opens a three-item
  menu (`openSearchMenu`, reuses `.pa-share-pop` styles): 站内搜索 →
  `window.openSearchOverlay(q)` (search-overlay.html pre-fills and runs the
  query), Google, and Google AI 模式 → `search?udm=50&q=` with `aiPrompt()`
  — the passage wrapped in a Chinese prompt naming the article (og:title) and
  chapter (`sectionForOffsets`); a URL has no system prompt, the instructions
  ride in `q`.
  Author-only `POST /reactions/pin` stores `pinned` with the same passage row;
  the selection toolbar shows 「划重点」 / 「取消划重点」 only when
  `isOwner()` is true. Pinned passages intentionally use the exact same mark
  class, underline, and reader panel as a normal reader underline—no author
  label or special color—and can be liked or commented on. They are not a
  reader signal and are omitted from `/reactions/top` and `/feedback`. A pin
  with no comments or likes shows only the underline, without a trailing
  marker; readers click the text to open it. If every mark is inside a link
  that keeps its normal navigation, a bare comment marker remains as fallback.
  `refreshReactionViews` repaints marker / panel row in place and only
  re-anchors when an underline or marker must appear or vanish. A passage without notes
  is anchored when `up > 0 || pinned > 0`; sharing alone does not create an underline.
  Local previews post only when `localStorage.annotationsApi` is set.
- **Passage 分享** (`sharePassage`, toolbar `.annotation-tb-share`, panel
  `.ap-react-share`): opens the article's share popover — `js/share.js` exposes
  `window.BlogShare.open(btn, { url, title, text, onShared, toast, card, filename })` — with
  `threadLink` when the passage has comments, else `shareLink` (`#hl=`), and
  the quote as text. The 「生成图片」 action calls
  `window.BlogPassageCard.render` from `js/passage-card.js`, bundled directly
  before `js/annotations.js` by `tools/build-js.sh`; it uses the full quote,
  up to two faint context lines from either end of its paragraph, author/avatar
  metadata from `.post-actions`, and a QR for the same passage URL. Each
  completed share = `countPassageShare` → `POST
  /reactions kind:'share'` (+1, no toggle, `share` column; the worker also
  bumps the article's `shares` row and the response's `shares` is forwarded as
  a `blog:stats` event for the header badge). A share alone does not underline
  a passage (only up does); the count shows in the panel row and the
  marker title. Dashboard 读者划出来的句子 has a 分享最多 tab.
- **Quote escaping gotcha**: `escapeMarkdown` must produce `1\.5px`, not
  `\1.5px` — a backslash before a digit is literal in GFM, the parsed quote
  gets an extra `\` and its hash no longer matches the `§ 原文位置` link.
- **Feedback loop (章节 / 已修正 / 修订简报)** — the
  point is to turn reader signals into work an AI can execute:
  - `section` = nearest `h2/h3` above the passage (`sectionForOffsets`, set on
    every selector by `selectorFromOffsets`, sent with every reaction POST,
    stored once per row). Comment header gets ` · 位于「…」` (`sectionNote`,
    parsed back by `parseBodyHeader` → `selector.section`); the Issue body too.
  - The former `建议修改` quick action has been removed; readers now use the
    normal `评论` action when they want to explain a problem or propose a change.
    Historical comments remain readable as ordinary comments.
  - `resolved` (`markResolved`, run in `syncViews`): a note **with an Issue**
    is resolved iff that Issue is closed (`loadIssueStates`: anonymous REST
    `GET /repos/{repo}/issues/{n}` per distinct number, cached in
    `localStorage["issueState:<repo>#<n>"]` — open 10 min, closed 1 day; only
    source of truth for issue-backed notes). Without an Issue: an owner reply
    matching `RESOLVED_RE` (已修正 / 已修复 / 已更正 / 已改正 / 已订正 / 已采纳) or a
    🎉 `HOORAY` on the note (`parseVotes` now carries `hooray`). Effects:
    `mark.is-resolved` (green solid line),
    `.annotation-marker.is-resolved` + ✓, `.ap-comment.is-resolved` +
    `.ap-resolved-badge`, `renderHotPassages` skips `passageResolved(p)`.
    Reaction-only passages have no GitHub object: editing the text orphans
    them and they simply stop rendering. A passage with only a reaction is
    never considered fixed; the note status is the sole resolution signal.
  - Orphans (`renderOrphans`) show the first 24 chars of the quote + author
    (title = full quote + section) under 「N 条划线评论对应的原文已修改」.
  - **Figures** (`js/figures.js`, loaded before annotations.js): every `p > img`
    becomes `figure.post-figure > span.fig-media > img + div.fig-tools >
    (button.code-copy.fig-zoom + button.code-copy.fig-feedback) +
    figcaption.post-figcaption (.fig-no 「图 N：」 + .fig-title = alt)`; every rendered
    `.mermaid` gets its `svg` wrapped in the same `.fig-media` (inline-block,
    `width` = the svg's `max-width`, so it shrink-wraps the drawing), a `.fig-tools`
    strip (code-copy's button · 放大 · feedback) and the caption as the `.mermaid`'s
    next sibling (title = Mermaid front matter `title:` or a first-line `%% 图：…`
    comment). For pictures, diagrams and tables the strip **floats on the
    block's own top-right corner** (`.fig-media > .fig-tools` on the
    shrink-wrapped picture / svg, `.table-tools` on the `.table-responsive`
    anchor), white translucent pill, **hidden until hover / focus-within**
    (`@media (hover: hover)`) and always shown on touch screens. History:
    hover-only on the picture's corner → always-on on the block's corner
    (2026-09-20) → the caption row, always visible (2026-09-27, the block-corner
    strip covered a table's header cells: 「拷贝和评论按钮总是覆盖住文字」) →
    back to the corner, hover-revealed (2026-09-28, the caption-row strip was
    「太隐晦了，也不好看」). Code blocks carry the strip in their header bar
    (next bullet). Click handler stops propagation. **Author-only 下载图片**
    (`.fig-download`, octicon download, 2026-11-11, 「只能我可以下载图片，避免盗图」):
    `figures.js` adds it to picture / Mermaid strips only while `blog:viewer`
    equals `.post-actions[data-author]` (removed on logout; CSS also hides it
    without `html.author-ok`), and lazy-loads `js/figure-export.js` (not in
    the bundle; its `asset_v` and wechat-export's ride on the bundle's
    `<script data-figure-export-v data-wechat-export-v>` in `footer.html`),
    whose menu re-checks `BlogFigures.isAuthor()`. `FigureExport.png(fig)` =
    the whole figure at natural size regardless of viewport: Mermaid → the
    *live* SVG cloned, computed styles of the `<foreignObject>` HTML inlined,
    the KaTeX faces it uses fetched from jsDelivr and embedded as data-URL
    `@font-face`, drawn at 2× via a `data:` URL (Chrome does not taint); on
    any failure (Safari taints foreignObject) it falls back to
    `WechatExport.mermaidToSvg` (the htmlLabels:false + `texToText`
    re-render, factored out of `mermaidToPng`). 「下载 SVG」 for Mermaid is
    that pure-SVG re-render (no foreignObject → opens in Figma / Keynote);
    for an SVG `<img>` it is the file itself; raster `<img>` gets PNG + 原图.
    Files are `<slug>-fig-<N>.<ext>`. The same `png()` feeds the passage
    share card when the shared passage is a picture / Mermaid caption
    (`figureForCaptionPassage` in annotations.js, for every reader, no
    screen-capture permission needed; `captureBlock` stays the fallback and
    the path for tables / code). Gating is client-side deterrence only — the
    SVG is in the DOM. `code-copy.js` marks the
    anchor `data-code-copy` once it has added its button — without that the
    two MutationObservers would keep adding copy buttons to every diagram; the
    table copy menu is `position: fixed`, placed under its button on open
    (inside the scrollable `.table-responsive` an absolute menu got clipped /
    added a scrollbar), and closes on clicks outside the menu / its button, on
    Escape and on page scroll. The figure button
    only *selects* the caption title (scrolling the caption to the viewport centre
    first when it is off-screen, focusing it, flashing `.is-picked`) —
    annotations.js' `selectionchange` shows the normal toolbar, so a picture's
    passage is its caption text (stable while the alt is). `figcaption` is in
    `BLOCK_SELECTOR` (panel goes right under it); a mark inside a caption sets
    `.has-note` on it and CSS `:has()` outlines the figure. `feedback-brief.js`'s
    `articleFromHtml` turns `img[alt]` into text so those quotes still anchor in
    the static HTML. Writing rule: **alt is required and reads as a caption**;
    「图 N」 alone is the fallback and re-numbers when a figure is inserted.
  - **Tables** (`js/code-copy.js` + `js/figures.js`): every table in the article
    body gets a copy button and a feedback handle, excluding comments, annotation
    panels, series TOC, and related posts. The copy menu offers TSV, Markdown,
    and HTML. Every table also gets a caption under it, like a figure's:
    `<div class="post-figcaption table-caption">` 「表 N：标题」 (「表 N」 when
    untitled), tables numbered in document order, independently of 图 N. The
    title is written **Pandoc style — a paragraph right after the table
    starting with `Table:` or `表：`** (`表1：` also works, the number is
    dropped; inline markup kept):

    ```
    | a | b |
    |---|---|

    Table: 各调度器对比
    ```

    `_plugins/table_captions.rb` (`:documents, :post_render`, posts only)
    folds that paragraph into the table as a real `<caption>` at build time,
    so the static HTML / feed / WeChat export / review pages carry it without
    JS (CSS `caption-side: bottom` while it is still native); HTML tables can
    write `<caption>` directly. `figures.js` then moves the caption's nodes
    into the `.fig-title` under the table (it also accepts the raw `Table:`
    paragraph on pages the plugin does not process). **Merged cells**: a body
    cell that is only `^^` (MultiMarkdown) is merged into the cell above it —
    `_plugins/table_rowspan.rb` (same hook) drops the cell and puts `rowspan`
    on the one above; `^^` under a header row stays text, `` `^^` `` in code is
    not a mark; tests in `tools/table_rowspan.test.rb`. Feedback handle: titled →
    selects the title (the passage, stable while the title is); untitled →
    the `<thead>` row (「表 N」 renumbers), a header-less table → the whole
    table. `.table-caption` is in `BLOCK_SELECTOR` and `blockFor` redirects a
    table cell's panel to the caption, so a note on a table lands under its
    caption and `:has()` outlines the table.
  - `js/table-select.js` adds spreadsheet-style rectangular selection to
    article tables: mouse-only, a drag becomes a cell selection when it
    crosses a cell boundary; a drag within one cell remains native text
    selection, and touch input does not activate it. A single-row rectangle
    becomes a native range on mouseup; a multi-row rectangle stays selected.
    `window.BlogTableSelect.current()/clear()` is the seam read by
    `annotations.js`: the first non-empty cell anchors actions, the rectangle
    positions the toolbar, TSV powers copy/search, and Markdown pre-fills
    comments. Comment selectors persist their rectangle as a
    `-cells-R-C-DR-DC` suffix on the § link; `.ts-note` and its edge classes
    draw an amber box around those cells while the first cell remains
    underlined and clickable. Mousedown on `.annotation-toolbar` or
    `.pa-share-pop` preserves the rectangle; hiding the annotation toolbar
    clears it. Copying a selected rectangle writes TSV plain text and an HTML
    table.
  - **Fenced blocks** (`js/figures.js` `decorateCode`, 2026-09-30): every
    `pre` in the article (rouge's `.highlighter-rouge` wrapper, or a bare
    `<pre>` from an untyped fence, which gets wrapped in a `div`) becomes
    `.code-block[data-kind]` with a **header bar on top**, VitePress style,
    instead of the corner strip: `div.code-header > .fig-no 「代码块 N：」 +
    .fig-title + .code-lang + .fig-tools (copy · feedback)`. Kind: 「文本块 N」
    when the fence has no language or `text` / `txt` / `plain` / `plaintext`
    (shell output, logs, trees), 「代码块 N」 otherwise; two independent
    sequences; the panels of a `.code-tabs` group share one number and hide
    the language tag (the tab bar has it). Always visible (no hover — phones).
    The title is written **on the fence, MDX style**:

    ````
    ```cpp title="Dispatcher::call 的完整签名"
    ```
    ````

    kramdown's GFM fence takes only a language (`\S+`, then end of line — a
    `title=` after it turns the block into a paragraph), so
    `_plugins/code_titles.rb` (`:documents, :pre_render`) rewrites the source:
    the title moves onto a kramdown block IAL before the fence,
    `{: data-title="…"}` (merged into an existing `{:.no-lineno}` etc.; a
    blank line is inserted first when the fence directly follows text — an
    IAL right after a paragraph line belongs to the paragraph). kramdown puts
    the attribute on the rouge wrapper (`<div data-title="…" class="language-x
    highlighter-rouge">` — attribute order varies, `code_lines.rb`'s `BLOCK`
    regex allows attributes before `class`) or on the bare `<pre>`. Fences
    inside a longer fence (a ```` block showing the syntax) are left alone.
    Feedback handle: titled → `pick()`s the title (the passage, stable across
    edits to the code, readable in the comment / brief); untitled → the first
    `span.line` (from `code_lines.rb`), not the whole `<code>` as before
    (2026-09-13 – 09-30: any edit orphaned the note). A mark inside
    `.code-header` sets `.has-note` on it and `:has()` outlines the whole
    `.code-block`; `blockFor` sends a note on the header or on a code line
    under the whole block. `wechat-export.js` turns a titled header into a
    small 「代码块 N：标题」 line above the block and drops untitled ones.
    Styles `.code-block` / `.code-header` in `less/annotations.less`.
  - **Section-level reactions** (`renderChapterBars`, `chapters` map): anonymous
    likes, no selection needed. Same worker route and table,
    `quote = '§ ' + title` (`CHAPTER_PREFIX`), `section = title`,
    `loadReactions` splits `§ ` rows into `chapters` so they are
    never anchored as passages. Only pages that lay down an empty
    `.sec-react[data-title]` placeholder get buttons — today just the ♡ under
    every 随笔 entry (see Moments). Article headings carry **no** buttons;
    legacy heading rows in D1 are not surfaced. `.sec-react`
    stays in `EXCLUDE_SELECTOR`, wechat-export's `REMOVE` and `headingText()`.
  - **修订简报** lives only in `/admin/stats.html` (`#brief=/slug.html`, a
    `<select>` of `window.DASH_POSTS` and a 「简报」 link per 文章榜 row — one
    URL to remember, no CLI twin). The aggregation is **`js/feedback-brief.js`**
    (UMD: `window.FeedbackBrief` in the browser, `require()` in Node — shared
    with `tools/feedback-queue.cjs`, keep it I/O-free and DOM-agnostic: callers
    pass `dom.parse(html) -> Document`): `parseNote` (mirrors `parseBodyHeader`),
    `articleFromHtml` (`.post-container` text + h2/h3 offsets), `sectionAt`,
    `analyze` → `{ todo, done, lost, plain, chapters, score… }`, `render` → Markdown.
    `openBrief` fetches worker `GET /feedback?path=` (D1: up/share reactions,
    section and chapter rows, views, 点赞, shares), the Discussion via the worker's
    anonymous `/discussions?term=` relay, the repo's `划线评论` issues (REST,
    `state=all`, filtered by `body` containing the path — gives 已修正) and the
    live article. Passage score is `up × 0.5 + Σ notes(1 + votes)`; sections:
    章节热度 / 待处理 / 普通评论 / 其他 open Issue / 未定位（原文已改）/
    已修正 / 给 AI 的修订指令. `analysis.score` sums actionable passage and
    plain-comment feedback for the weekly Action threshold. Output is a `<pre>` +
    「复制 Markdown」. Links use `siteUrl` (local builds show localhost). The
    dashboard's 待处理 block lists open `待修订` issues first (with a 「简报」 link
    parsed from the marker), then `划线评论`, then `dead-links`.
- **最受关注的段落** (`renderHotPassages`, `.ac-hot` above the comment list):
  passages ranked by `赞 + 2 × net comment votes + comments`, shown
  only when there are 2+ scored passages, max 3; clicking scrolls to the
  passage and opens its thread. Re-ranked on every vote / reaction.
- **Page views**: `loadViews()` → `POST /views {path}` once per browser per
  post per day (`localStorage["viewed:<path>"]`), otherwise `GET /views`;
  localhost never increments. The worker keeps `views(path, count)` in a D1
  database (binding `DB` in `wrangler.toml`; without it the route is 501 and
  the counter is simply not shown) and, per Beijing day, `views_daily(path,
  day, count)` for the dashboard trend. Handed to `share.js` via `blog:stats` for
  the `.post-stats` badge in the post header (all three post layouts).
- **Spacing gotcha**: the theme's `.post-container img { margin: 1.5em auto
  1.6em }` hits every `<img>` inside the in-flow panel — avatar rules must
  reset `margin: 0` or replies get ~40 px of phantom whitespace.

On load the thread is fetched, comments of that shape are parsed into a W3C
`TextQuoteSelector` (exact = blockquote text), anchored exactly or fuzzily
(`js/vendor/approx-string-match.js`, MIT, Hypothesis' algorithm) and wrapped in
`<mark class="annotation-hl">` (one mark per text piece carrying every covering
id — overlaps never nest). Marks are a dashed amber underline, no background
(WeChat-reading style; `.is-multi` = solid line, wash on hover only) — teal
dashed is reserved for `.inline-tip`. Each distinct passage gets a `.annotation-marker`
(comment icon + count) after its last mark; clicking it or the highlight
toggles the **thread panel** below the paragraph: notes, replies, and an editor
to join. Anchors that no longer match are listed under the comment hint as
"未能定位". Only one panel exists (`panelState`); it is re-rendered after
re-anchoring.

- **Links**: `#annot-<hash>` opens a thread, `#hl=<readable text>` (from
  passage `分享` of an uncommented passage) flashes a passage for 2.5 s. Both are handled by the script on
  load *and* on `hashchange` (giscus opens `§ 原文位置` in the same tab). No
  Text Fragment (`:~:text=`) is emitted any more: browsers hide it from
  `location.hash`, its native matcher breaks on footnote markers, and its purple
  `::target-text` highlight never goes away. Old links with `:~:text=` are
  still parsed.
- **Data path**: the browser cannot call `giscus.app/api/*` (CORS is limited
  to giscus' own origin) or GitHub GraphQL anonymously, so
  `tools/annotations-worker/` is a thin Cloudflare Worker that relays
  `GET /discussions?term=` (giscus public API, 60 s edge cache, `&t=` bypasses),
  `POST /token` (giscus session → GitHub token), `POST /discussions`
  (create the thread for a post nobody commented on yet), the optional
  `POST /issues` (needs the GitHub App credentials, above) and the optional
  `GET`/`POST /views` page counter (needs the D1 binding). Deploy with
  `wrangler deploy` (see its README) and put the URL in `_config.yml`
  `annotations.api`; an empty `api` disables the feature.
- **Login** = redirect to `giscus.app/api/oauth/authorize?redirect_uri=<page>`;
  giscus comes back with `?giscus=<session>`, which `takeSessionFromUrl()`
  stores in `localStorage["giscus-session"]` (JSON string, same as giscus'
  client.js did) and strips from the URL. The worker exchanges the session for
  a GitHub token and the browser calls `api.github.com/graphql` directly. The
  viewer is fetched once (`fetchViewer`, `onViewerKnown` re-renders every
  editor and list); 「退出」 clears the session (`logout`). This relies on
  giscus' OAuth/API endpoints, which are stable but not a public contract —
  any failure degrades to a "复制内容" button (paste on GitHub). Editor drafts
  survive the login round-trip in `sessionStorage`.
- **Local dev**: `cd tools/annotations-worker && npx wrangler dev` (no login
  needed, talks to the real giscus API), then in the console
  `localStorage.annotationsApi = 'http://localhost:8787'`. A static JSON with
  the `{discussion:{comments:[…]}}` shape served with CORS also works for
  testing anchoring. `window.BlogAnnotations` exposes
  `reload/anchor/buildIndex/annotHash/threadLink/shareLink/buildCommentBody/
  parseComment/parseVotes/openThread/closePanel/logout/list/comments`.
- **Interplay with footnotes / tips / formulas**: the text index excludes footnote
  markers (`sup[id^=fnref]`, `a.footnote`, `.reversefootnote` — footnote *bodies*
  are indexed and can be annotated), annotation markers/panels and the comment
  section. Rendered Mermaid label text inside `.mermaid svg` is indexed, except
  SVG `style` / `title` / `desc` and figure tools; each label is a quote boundary,
  and tapping a label selects that one label. **KaTeX**: `.katex-html` (the glyphs)
  is excluded, but the TeX source in the MathML `<annotation>` is indexed
  (`isExcluded`), so a formula is a passage whose `exact` is `s = 8192` /
  `\frac{a}{b}` as written; a selection boundary inside a formula takes the
  whole formula (`currentRange`). The `<mark>` then sits in the hidden MathML,
  so `markHost(mark)` (= the `.katex`) carries the visible classes
  (`.katex.has-note` + `.has-issue/.is-resolved/.is-new`), the
  click handler and the marker (`insertMarkers` puts it after the formula).
  Any selected text >= 1 char shows the toolbar (single characters allowed).
  `<mark>` wraps text nodes only, so
  bound events and `data-tip` on `.inline-tip` / `sup` survive. Hover on a
  tip still shows the tip popover (annotations have no hover UI); clicking a
  highlight inside a tip opens the thread panel with `stopPropagation`;
  highlights inside `a.external-link` let the link navigate (use the marker).
  `window.InlinePopover` (exported by `js/inline-popups.js`) is only used for
  `scrollToTargetWithOffset` / `renderMathIfPresent`.
- Anchoring waits for `richcontent:rendered` when the post has Mermaid/KaTeX
  (6 s fallback) and re-anchors on every later event. Styles live in
  `less/annotations.less` (appended by hand to both CSS bundles).

## Writing a deck

Decks are ordinary Markdown; kramdown renders the file and the layouts split
the HTML on every `<hr>` into slides. One file gives two pages:

- `/slides/my-talk.html` — `_layouts/slides.html`, the **landing page**, laid
  out like a web PowerPoint: a thumbnail rail on the left (one miniature per
  page — the slide HTML in a 1280×720 box scaled by CSS transform, styled
  after the white theme, `data-background*` honoured; current page marked
  and kept in view; click = jump) and the deck playing large on the right
  (16:9 iframe + a bar: 上一页 / 下一页 / `n / N` / PDF / 新窗口 / 全屏;
  `js/slides-player.js` drives the iframe's `Reveal` directly — same
  origin). Above: the post-style header meta (author · date · pages · 阅读 /
  点赞 / 评论 via `.post-stats`); below: the action bar and the comments.
  Views / likes / the Discussion are keyed on this URL like a post. Position
  in the URL is `#/N` (replaceState). Under 992 px the rail becomes a
  horizontal strip beneath the player. Styles: `less/slides.less`.
- `/slides/my-talk/play.html` — `_layouts/deck.html`, the bare reveal.js
  presentation, generated by `_plugins/slides_deck.rb` from the same file
  (front matter copied, `sitemap: false`, `noindex`, canonical → landing
  page). `?embed` (what the player loads) hides the back link, reveal's
  controls / slide number and leaves the hash alone. Use this URL for
  `keynote` posts' `iframe:`, for `?print-pdf`, and for presenting.

- Create `slides/my-talk.md` with `layout: slides` and `permalink: /slides/my-talk.html` in the front matter.
- Separate slides with `---` and **always leave a blank line before it**,
  otherwise Markdown reads it as a setext `<h2>` underline and the slide is
  not split.
- Math is `$$…$$` (inline and block), exactly like posts. **Never write
  `\(…\)` / `\[…\]` in the Markdown**: kramdown treats `\(` as an escaped
  parenthesis and emits a bare `(`, so the slide shows raw TeX in brackets —
  `(\text{Attention}(Q,K,V) = …)`. 17 decks written on 2026-09-30 … 10-05 had
  this and were converted in bulk (191 inline + 10 blocks).
- `<!-- v -->` inside a slide creates vertical (nested) sub-slides.
- `<!-- .slide: data-background="#1c1f26" -->` puts reveal.js attributes on the
  current `<section>`.
- `{: .fragments}` on a list reveals it one item at a time; `{: .fragment}`
  reveals any single element.
- Speaker notes: `<aside class="notes" markdown="1">...</aside>`, shown with `S`.
- Export: open `/slides/my-talk/play.html?print-pdf` (the PDF button) and print from the browser.

### Series decks (`slides/<date>-<series-key>.md`)

One deck per series, the series' essentials for a talk: front matter
`series: <key>` (the `/slides/` index groups decks by the series' learning
map with it) and `permalink: /slides/<key>.html`; `_data/series.yml` gets
`slides: /slides/<key>.html`, which `series-nav.html` (the in-post series
box: 「系列总览 · 幻灯片」) and the `/series.html` tree link. The overview
post gets a **deck card at its end** automatically: `_includes/series-deck.html`
(called by the three post layouts right after `<!-- /article -->`, before the
action bar) finds the series whose `overview:` is the current URL and, if it
has `slides:`, renders `deck-card.html` — cover miniature (the landing page's
`.deck-thumb-*` styles; headings as `.th1/.th3` divs so they stay out of the
outline), page count from `deck-meta.html` (counts `---` and `<!-- v -->` in
the deck's Markdown, +1 for the cover), the deck's `subtitle` as the one-line
description, 在线播放 / 新窗口 / PDF. `.deck-card` is site-wide CSS (a
220px | 1fr grid in `less/slides.less`), so the tiles of the `/slides/` index
are `.deck-tile` (styled inline in `slides.html`) — they once shared the
class and every tile got split into miniature | text on tablets (2026-10-01).
So wiring a new deck is the `series.yml`
line alone — **do not** write 「本系列另有一份幻灯片…」 into the overview's
prose (29 such sentences were removed on 2026-09-30; the card at the end,
after the reader knows what the series is, reads better than a link in the
introduction — B inline player / C keynote header / D filmstrip were tried
and dropped: a mostly blank 16:9 cover slide in the prose column looks like
a hole). Shape: cover → the question the
series answers → one overview Mermaid → **one horizontal slide per body
post** (a one-sentence conclusion + the post's key figure or table + its
numbers; details, code and failure modes go into `<!-- v -->` sub-slides)
→ the threads running through the series → misconceptions → next steps.
Speaker notes carry the talking points and the post URL. Content is lifted
from the overview / recap / per-post 小结 and existing `img/in-post`
figures — no new experiments. **Keep the deck in sync with its posts** (author, 2026-11-12:
「以后改动文章，要同步刷新幻灯片」): any change to a series post — content,
numbers, conclusions, figures (new or redrawn SVG, edited Mermaid source),
renumbering or reordering — updates that series' deck in the same change
(the slide's conclusion line, table / figure, speaker notes; Mermaid copied
from the post's current source), then `check-render.cjs slides/<key>/play`.
Same-name SVG edits reach the deck automatically, but its caption, numbers
and notes still need checking. `slides/2026-09-28-math-for-ai.md` is the
template.

Pictures first: a slide is a figure (or one table) plus one or two lines
of summary — the picture carries the point, the words caption it. Reuse
the post's `img/in-post` figures and Mermaid; readers click any picture
or diagram in a deck to open it in the posts' lightbox (`js/diagram-zoom.js`,
loaded by `deck.html`, Esc closes; reveal's keys are muted while it is
open), so axis labels that are small on the slide are still reachable.

Density rules for the 1280×720 canvas (base font 36 px, set in `deck.html`
and mirrored by the miniatures in `less/slides.less`): an `h2` that wraps
costs ~130 px — keep titles to one line; a figure on its own line is
scaled to the slide width and capped by `max-height` (480 px default;
`![…](…){: style="max-height: 440px"}` under a two-line conclusion,
~420 px above one bullet, ~380 px above a 5-row table); ≤ 6 short bullets
or one table per slide. `tools/check-render.cjs slides/<key>/play` (it
shows every slide while measuring — reveal keeps the others
`display:none`) reports `overflow` = slides whose content is taller than
720 px and FAILs on it; split the slide or push detail down a sub-slide.
`hoverflow` = any element whose box sticks out past its slide's right or
left edge (a bold line that does not wrap) — shorten the line; FAILs the
same way.
Mermaid on a slide: a wide LR graph renders ~280 px tall with unreadable
labels — prefer TB inside subgraphs with subgraph-to-subgraph edges
(Mermaid ignores `direction` once node-to-node edges cross subgraphs),
which fills the 480 px cap.

`slides/reveal-demo.md` is a live demo of all of the above. `/slides/` lists
the decks (cards link to the landing page; 全屏播放 / PDF go to `play.html`).

## 随笔 / Moments (`/moments/`)

Short notes in a flomo-style card stream (left sidebar: stats · recent / yearly
heatmap · 随机漫步 · 每日回顾 · tag tree · months) — the third content type next
to posts and decks. **One file per month**, `moments/YYYY-MM.md` (layout `moments` from
the `_config.yml` defaults; no other front matter needed), entries under dated
headings, any order, rendered newest first:

```markdown
## 2026-09-21 08:02 @深圳湾      date · optional HH:MM · optional @place
早起跑了五公里。#跑步 #读书/开源    plain Markdown; `#标签` anywhere in the text
                                   (flomo syntax, `父/子` = a sub-tag) → chip +
                                   tag page; `C#`, `&#39;`, `#1`, URL `#/song` are not tags

![](/img/moments/2026/09/a.webp)   image-only lines in a row = one gallery
![](/img/moments/2026/09/b.webp)   (1 large · 2 / 4 two columns · 3+ a 3-col grid)

Each entry has a shareable page at `/moments/<id>.html`; its date link and
share link point there while the month stream and heatmap still point to the
month anchor. Entry pages show backlinks, shared-tag recommendations and
`og:image` from the first original picture. In Markdown, `[[id]]` links to
another entry (not inside code); author-only 批注 opens the publisher with that
reference prefilled. A Moments share menu can generate a PNG card with a QR
code to the entry page.

Month pages, `/moments/` and tag pages have a compact filter bar. Search terms
match text, tags or place across all entries; 有图 / 有引用 / 有批注 and the
inclusive month range combine with AND. Results link to entry pages, highlight
matched terms and show up to 50 cards at a time. The query string preserves a
shareable filtered view; clearing filters restores the current stream. The
sidebar heatmap switches between 17 weeks and 53 weeks (saved as
`localStorage["moments-heat"]`); the yearly grid scrolls to the newest week.
Tag chips and the sidebar tree sort siblings by most recent use, then count.

The daily review workflow (`.github/workflows/moments-review.yml`) sends the
Shanghai-date review at 08:00 using `SERVERCHAN_SENDKEY` and/or `PUSHPLUS_TOKEN`;
run `node tools/moments-review.cjs --dry-run` locally (or set `REVIEW_DATE=YYYY-MM-DD`
to preview a fixed date). Manual workflow runs also support `dry_run`.

The build caches a 640px WebP thumbnail for each local Moments image under
`.jekyll-cache/moment-thumbs/`. Multi-image galleries display thumbnails and
link to the originals; a single image keeps the original as `src` with a
thumbnail `srcset`. The thumbnail is also used by the `/moments/index.json`
sidebar cards. Tapping a gallery opens its original images in the lightbox,
with previous / next buttons, a counter, arrow keys and fit-scale swipes.

> 人生到处知何似，应似飞鸿踏雪泥。   blockquote = quote card, line breaks kept;
> —— 苏轼《和子由渑池怀旧》          a last line starting —— / — / -- is the attribution

https://music.163.com/#/song?id=347230   a line that is only a URL of 网易云 /
                                         QQ 音乐 / Spotify / Apple Music, or an
                                         .mp3/.m4a/.ogg link = a player card
```

`tools/moment.py "文字" [--at 地点] [--img a.jpg …] [--quote "…" --by "…"]
[--music URL] [--tag 读书 跑步/马拉松] [--time "YYYY-MM-DD HH:MM"]` appends an
entry (tags go after the text as `#读书 #跑步/马拉松`) (images →
`img/moments/YYYY/MM/*.webp` via cwebp, ≤ 1600 px); with no arguments it opens
the month file in `$EDITOR` under a fresh heading.

From the phone: `/moments/post.html` (`moments/post.html`, layout `bare` = the
site `<head>` and nothing else; `js/moment-post.js`, **not** in `blog.min.js`;
`less/moment-post.less`, `.mp-*`; `pwa:` front matter → `head.html` emits the
manifest `moments/post.webmanifest` + apple-touch-icon
`img/moments/post-icon-{180,512}.png`, so 「添加到主屏幕」 gives a stand-alone
app). Sign in = the comments' giscus OAuth (`localStorage["giscus-session"]`
→ worker `/token`); the page shows the existing tags as chips
(`site.data.moments.tags`), shrinks pictures in a canvas (≤ 1600 px, WebP or
JPEG), previews the card with the `.moment` styles and POSTs to the worker's
`/moments`, which — only for the repo owner — commits the entry + pictures
to `master` as the GitHub App (Contents: write), in the `moment.py` format;
the deploy workflow publishes it. Optional Worker secret `MOMENT_KEY` enables
API-key JSON or `text/plain` posting on `POST /moments` only; author tools
remain GitHub-login-only. The post page alone registers `/moments/sw.js`:
the app shell works offline, Android shares are staged in IndexedDB, picture
drafts survive reloads, and network failures queue for ordered retry. A
short-lived localStorage card shows a submitted entry until deployment.
`noindex`, `sitemap: false`. Opened as
`post.html?edit=YYYY-MM/<id>` (the 编辑 link on a card) it loads that entry
(worker `GET /moments`, parsed back into the fields; `raw` = non-canonical
body, edited as Markdown), saves with `PUT /moments { month, id, … }` (kept
pictures are sent as `{ url }`, the block is rewritten in place, orphaned
pictures deleted) and has a 删除 button (`DELETE /moments`). Details and the
one-off App permission setup: `tools/annotations-worker/README.md`.

Before upload, `js/moment-video.js` uses vendored Mediabunny 1.58.1 (MPL-2.0)
to convert supported videos to H.264, short side ≤ 720, about 1.2 Mbps, with
AAC at 96 kbps. This reduces the cost of overseas downloads for readers in
mainland China (~110 KB/s). Compression is skipped for already compliant
H.264; if WebCodecs/decode support is unavailable, conversion fails, or the
result is not smaller, the original is used (the uploaded file must still be
≤ 50 MB). With both `MomentVideo` and `VideoEncoder` available, the source
limit is 500 MB; otherwise it is 50 MB.

Each card's foot (`_layouts/moments.html`, wired by `js/moments.js`): the ♡,
评论, 分享 (`.moment-share` → `window.BlogShare.open` of `js/share.js` — the
same popover as articles: system sheet / 微博 / X / LinkedIn / 微信二维码 /
复制链接; Moments cards also get a generated PNG with a QR code. A completed
share counts on the month path via `POST /shares`) and
`.moment-own` (编辑 → the edit mode above, 批注 → a new `[[id]]` reference,
删除 → `DELETE /moments` after a confirm, then the card fades), shown only
when `js/annotations.js` reports
the signed-in viewer (`blog:viewer`) = `site.github_username` — so on month
pages, where the comments sign the author in; tag pages have no comments and
show no 编辑 / 删除. The `.moment-own` controls also pin/unpin via
`POST /moments/pin`; tag pages can rename or merge tags via `POST /moments/tags`.
`_data/moments.yml` is the pin source of truth (`pinned: []`); only the front
door renders a pinned block. `e.month` (`YYYY-MM` from the page URL) gives the
`?edit=` target and `data-month`.

How it is built (`_plugins/moments.rb`):
- `:site, :post_read` gives each month page `permalink: /moments/YYYY-MM.html`
  (pages do not get `.html` from the site's `/:title.html` style, and the
  worker's `VIEW_PATH` wants it), `date` (the 1st), `month`, `title`.
- `Moments::Generator` (`:low`) splits `page.content` on the `## YYYY-MM-DD…`
  headings, renders each entry with the site's kramdown converter (no Liquid),
  applies the gallery / quote / music rewrites and stores
  `page.moments = [{id, url, page, date, title, time, has_time, place, tags, html,
  text, img, refs_in, related}]` (id `YYYYMMDD[-HHMM]`, `-2` … on collision; title =
  `2026-09-21 08:02`, the section / reaction quote; url = month URL + `#id`;
  img = first image thumbnail). `Moments::Thumbs` uses `cwebp -q 78 -resize
  640 0` without upscaling, caches by source mtime and size under
  `.jekyll-cache/moment-thumbs/`, and registers each thumbnail as a static
  file; without `cwebp`, original image URLs are used. `#标签` (`Moments::TAG`) are linked to
  `/moments/tag/<标签>.html` before kramdown (`link_tags`; a `读书/开源` tag
  lands at `tag/读书/开源.html` and counts for `读书` too).
  `site.data.moments = {months, entries, tags, heatmap, stats}` feeds
  `moments.xml` (one `<item>` per entry, 30 newest, `<link>` = entry page,
  `<guid>` = month URL + `#id`, tags as extra `<category>`),
  `archive.html` (`[Moments]` rows) and the
  sidebar (`tags` = hierarchy ordered by each sibling's most recent use, with
  `{tag, url, count, last, depth}`; `heatmap` = 17- and 53-week grids ending on
  the same week as `site.time`, Monday first; `stats` = entries / tags / days).
  Generated pages: `/moments/` = `PageWithoutAFile` copy of the newest
  month (`is_index`, `canonical` → month URL, which `head.html` honours,
  `sitemap: false`); one `/moments/tag/<标签>.html` per tag (`is_tag`,
  `tag`, `moments` = its entries across months, `sitemap: false`, **no
  comments section** — the 评论 link goes to the month page's `#comments`);
  `/moments/<id>.html` = one entry page (month comments, no embedded comments);
  `/moments/index.json` = `[{id, url, date, month, time, place, tags, text, img,
  quote, refs}]` with entry-page URLs for `js/moments.js` (随机漫步 picks one
  at random; 每日回顾 shows entries from the same day in earlier years, else
  the same day-of-month in earlier months, else hides itself) and
  `js/moments-filter.js` (filters all entries, writes filter state to the URL,
  and toggles the heatmap range).
- `_layouts/moments.html` iterates `page.moments` — never `{{ content }}`.
  `.moments-grid` = `aside.moments-side` (`.ms-*` blocks) + the card stream
  `.post-container.moments` + `.post-container.moments-comments` (the comments
  include; it needs `.post-container` for annotations.less, and js/annotations.js
  takes the *first* `.post-container` — the stream — as its container).
  Markup per card: `li.moment#id[data-title] > .moment-head (a.moment-when >
  time, .moment-place) + .moment-body (html, tags as `a.moment-tag`) +
  .moment-foot` (`.sec-react` placeholder · 评论 → `#comments` · 链接; on tag
  pages no ♡ and 评论 → the month URL). `comments.html` / `.post-stats` use
  `page.comments_path` (= the month URL) so the `/moments/` copy shares the
  month's Discussion, views and reactions.
- Reader interaction reuses the post machinery unchanged: the container is
  `.post-container.moments`, so 划线评论 work; `sectionForOffsets` returns the
  enclosing `.moment[data-title]` as the section; the per-entry ♡ is a
  section reaction (`renderChapterBars` fills any empty
  `.sec-react[data-title]` placeholder — `data-kinds="up"`,
  `data-icon`/`data-icon-on` swap the glyph; quote
  `§ 2026-09-21 08:02` in `passage_reactions`). `figures.js` skips captions
  in `.moments` and opens `DiagramZoom` on a `.moment-pic` click.
  `EXCLUDE_SELECTOR` has `.moment-head, .moment-foot, .moment-music`.
- Search: one document per month page (`search_index.rb` skips `is_index` /
  `is_tag` pages; doc file `<month>.txt` because js/search.js derives it from
  the URL's last segment). The `#标签` text is part of the body, so it is
  searchable as is.
- Styles `less/moments.less`: `.moments-grid` (sidebar `@mo-side` 244px = 17
  recent heatmap columns, 53-week grid scrolls inside its panel, stream `@mo-main`;
  one column under 768px, sidebar blocks
  reordered with `order`), cards under `.post-container.moments` to outrank
  `css/github-markdown.css` (loaded after our bundle); do not use `<footer>`
  inside an entry — `blog.less` styles the tag for the site footer. New
  icons (`fa-shuffle` …) need `python3 tools/fa-subset.py`.

## Writing AI-Infra series posts

- **Every figure and every table has a title** (applies to all posts, not
  only the series). Images: the alt *is* the title (`![学习率调度与 batch 增长](…)`),
  never empty or a file name. Mermaid: first source line `%% 图：…` (after any
  `%%{init}%%`), or `title:` in Mermaid front matter. Tables: a paragraph
  right after the table, `Table: …` (or `表：…`), see the Tables bullet under
  the annotations section. The page shows 「图 N：title」 / 「表 N：title」 under
  the block; a bare 「图 N」 / 「表 N」 in a rendered post means a missing title
  and is a defect to fix. Titles are a noun phrase saying *what the reader is
  looking at* (「三种并行方式的通信量对比」), not a sentence, not the section
  heading repeated, no trailing period; the number is never hand-written (it
  is generated and would change when a figure / table is inserted).
- **Figures are Mermaid or SVG, not ASCII art.** ASCII boxes-and-arrows
  are allowed only when they genuinely say it better than a drawing — a
  call-stack tree whose indentation *is* the information, a one-line
  `A → B → C` that belongs in the sentence. Everything else in a ` ```text `
  block (timelines, memory layouts, state machines, data-flow boxes) is
  drawn; the whole vLLM series (04–14) and RL 01 were converted in 2026-10,
  one post per commit, after the user reviewed every figure in a preview.
  What those rounds settled:
  - Mermaid for plain flow / structure; hand-written SVG
    (`img/in-post/<post-prefix>-<name>.svg`, ≤ 760 px wide, `role="img"` +
    `<title>`/`<desc>`, inline CSS, generator scripts kept *outside* the
    repo) when geometry carries meaning (time axes, slot layouts, a table
    aligned row-by-row to a state machine). Render with headless Chrome and
    look at the PNG before showing it — no text may cross a box or the
    canvas edge.
  - A one-to-one mapping, an enumeration, or a 3-row 「层 | 关注点」 box
    diagram is a Markdown table (`Table:` caption *after* the table), not a
    figure.
  - Time-ordered interaction between components: **one time axis**, one
    row per component (CPU scheduler above, GPU worker below), colour blocks
    per segment, cross-row calls as vertical arrows landing exactly on block
    boundaries, a loop-back arrow for 「下一步」, sub-steps as an ordered
    list *under* the figure (never stacked inside the blocks). UML sequence
    diagrams and swimlanes were rejected — activation sub-steps read as
    self-calls.
  - Rectangles for time segments, resources, matrices, HBM/KV blocks and
    containers; rounded cards only for structural nodes; row / axis labels
    are plain text, not boxes. Arrows start and end on element edges and run
    straight. A table inside an SVG is one continuous grid with shared
    borders, not a stack of one-row boxes. Explanations sit beside the
    element they describe or go into the body text — no floating note boxes.
  - Keep the original figure's position and every fact in it; pseudo-code
    or arithmetic that lived in the ASCII block moves to a code block or
    list right under the new figure. Say why whenever the content (not just
    the form) of a figure changed.
  - Geometry checks the large-training round (series 7, 2026-10) added:
    compute the canvas height from the last element plus a margin, never a
    hand-tuned constant (a 4-panel figure lost its bottom panel and the
    caption overlapped it); split any title line longer than ~2/3 of the
    canvas into two lines — readers' macOS fonts run wider than the Linux
    render. Text in a segment is centred in *that* segment. When a figure
    overlays one partition on another (rank shard boundaries over parameter
    boundaries), take segment widths proportional to the original's cell
    counts, draw the overlay lines in their own colour at exactly the x of
    the boundary they mark, and label them.
  - ASCII tables converted by script break identifiers (`all-gather`,
    `ProcessTopology`) and shift cells; re-read every converted row column
    by column against the original before showing it.
  - Several agents push to master in parallel. If a rebase conflicts inside
    a converted block (e.g. a series renumbering changed 「第 N 篇」 in the
    old ASCII), keep the converted version, apply the new numbering, and
    check the post's 「第 N 篇」 set equals origin/master's before pushing.
  - From the platform-engineering round (series 11, 2026-10):
    - Correctness beats fidelity: check every figure against the pinned
      source and the post's own text; when the ASCII original is wrong or
      vague (lines that don't line up, a 「被替换为 X」 note), redraw it
      right instead of copying it, and say what changed. A note that says
      something is replaced / connected is drawn, not written beside it.
    - Every connector has a visible target box. Two labels on one arrow go
      one above, one below it. Sibling boxes share one text alignment
      (left), widths fit their text, multi-column boxes have even gaps.
    - Multi-line or hierarchical text inside a box becomes a (nested) list
      under the figure. Annotation lines don't wrap; if one must, indent the
      continuation to the first character after its label.
    - Call chains (A → B → C across components) are a box-and-arrow figure,
      not a table. Placement figures (MIG slices) must also show *why* an
      excluded placement is illegal — readers ask.
    - CRD / config field lists → unordered list; 要点回顾 → nested list or a
      table whose cells hold lists; 源码 / CRD 位置 → table. A repeated
      first-column value is merged with `^^` (rendered vertically centred).
    - If a table's title says three but the block has a fourth row, fix the
      title/text to four rather than dropping the row. Keep original
      symbols (`…`, `=`) that carry meaning.
- **Version/date rule:** a post may only cite software versions (and facts about
  them) released *before* the post's front-matter date. Check tag dates with
  `git log -1 --format=%cs <tag>` before pinning a version; pin an explicit tag
  (e.g. "NCCL 2.28.9", "PyTorch 2.12", "vLLM v0.23.0"), never "近期主线" or a
  local checkout. Pinned checkouts used so far live next to this repo:
  `../nccl` (v2.28.9-1), `../nccl-tests` (v2.18.3), `../pytorch-v2.12.0`,
  `../vllm-v0.23.0` (git worktrees of `../pytorch` / `../vllm`); series 7 adds
  `../pytorch-v2.13.0`, `../Megatron-LM` (core_v0.18.0), `../DeepSpeed`
  (v0.19.2), `../torchtitan` (v0.3.0), `../torchft` (v0.2.0),
  `../nvidia-resiliency-ext` (v0.6.0); series 6 (MoE post) adds `../DeepEP`
  (v1.2.1); series 8 uses `../vllm-v0.27.1`; series 11 (平台) and 12 (开源贡献) use
  `../vllm-v0.28.0` (series 11 only for CLI flags / metric names / OpenAI
  protocol fields; its platform components are pinned — tags released before the overview's
  2026-09-14, stated once in the overview's 组件与版本基线 — to
  Kubernetes v1.37.0, GPU Operator v26.7.0, k8s-device-plugin v0.20.0,
  Container Toolkit v1.20.0, DCGM Exporter 4.6.0-4.8.3, k8s-dra-driver-gpu
  v0.5.0, mig-parted v0.15.0, Network Operator v26.7.0,
  k8s-rdma-shared-dev-plugin v1.5.4, Multus v4.3.1, Kueue v0.19.4, Volcano
  v1.15.2, Kubeflow Trainer v2.3.0, KubeRay v1.7.0, Slinky slurm-operator
  v1.2.2, JobSet v0.12.0, HAMi v2.10.0, KServe v0.20.0, LWS v0.10.0, GIE
  v1.6.1, llm-d v0.9.0, llm-d-router v0.10.0, Triton v2.72.0, KEDA v2.20.2,
  OpenCost v1.121.2; shallow clones `~/Code/<repo>-<tag>` (e.g.
  `~/Code/kueue-v0.19.4`, `~/Code/triton-server-v2.72.0`), all citations
  re-verified against them on 2026-11-14); series 12 also uses
  `../pytorch-v2.14.0`. Series 9 (RL 后训练基础设施) will pin verl v0.9.0 and
  reuse `../vllm-v0.27.1` / `../pytorch-v2.13.0` / `../Megatron-LM`. Series 2 pins PyTorch v2.10.0 /
  vLLM v0.15.0 and series 5 pins vLLM v0.20.0 but have no local worktree —
  add one (`git -C ../vllm worktree add ../vllm-v0.20.0 v0.20.0`) before
  re-verifying their source citations.
  Series 13 (选修《ML 编译器内部》, key `ml-compilers`, dates 2026-11-21 …
  12-04) pins Triton **v3.8.0** (`../triton-v3.8.0`, detached at the tag;
  `.venv` = python3.12 with `pip install -e .` built on macOS — `triton-opt`,
  `triton-tensor-layout` and the gtest binaries live under
  `build/cmake.macosx-11.0-arm64-cpython-3.12/`; the LLVM pin is auto-downloaded to
  `~/.triton/llvm/`), LLVM/MLIR **23.1.1** (Homebrew `llvm`: `mlir-opt`,
  `mlir-tblgen`, `mlir-runner`, `opt`, `llc` with `nvptx64`/`amdgcn` targets),
  TVM **v0.26.0** (`../tvm-v0.26.0`, built in `build/` with Apple clang + Homebrew
  LLVM; use `PYTHONPATH=python`, never `pip install -e`). All IR in the posts
  was generated locally without a GPU: NVIDIA compiles run with
  `TRITON_PTXAS_PATH=/tmp/mlc/fakebin/ptxas` (a script answering `--version`
  with `release 12.9, V12.9.86` and touching the `-o` file), giving real
  ttir/ttgir/llir/ptx and a 0-byte cubin; the AMD path (`GPUTarget("hip",
  "gfx942", 64)`) needs nothing. Scratch scripts and dumps are in `/tmp/mlc/`
  (`triton/compile_matmul.py`, `compile_tma.py`, `compile_amd.py`,
  `compile_small.py`, `plugin/MulToShift.cpp`). Rebuild the fake ptxas if
  `/tmp` was wiped. Do **not** `cd` into `../tvm-v0.26.0`, `../pytorch-*` or
  `/opt/homebrew` from the blog shell — they ship their own AGENTS.md whose
  rules then leak into the session; run their commands with `workdir` or
  absolute paths. `lit` must be `< 20` in the Triton venv (Homebrew's lit 23
  rejects Triton's `lit.cfg.py`).
- **Series membership** is front matter, not prose: `series: <key>` where
  `<key>` is an entry in `_data/series.yml` (`name`, `overview` URL, optional
  `level: 1|2|3` = 入门 / 进阶 / 深入; missing levels have no chip). Members
  are ordered by date; the layouts render the top box (`series-nav.html`,
  since 2026-09-28 a dev.to-style `.series-box`: one line 「系列 《…》 第 N / X
  篇 · 目录 ▸」 folding open into the parts + a 上一篇 / 下一篇 line; it keeps
  the `.series-nav` class the WeChat export / annotations exclude; it
  overrides the generic `.post-container details` box from extras.less), a
  「本系列」 list under the OUTLINE panel on wide screens (`series-side.html`,
  in the sticky catalog column of the three post layouts; the outline's
  `max-height` shrinks when it is present), the same box again at the bottom
  with the list unfolded (`series-toc.html`; it keeps the 上一篇 / 下一篇 line
  although the pager below repeats it — the two boxes should look alike) and
  a series-aware pager (`post-pager.html`,
  chronological Previous/Next for non-series posts). Do **not** hand-write
  the nav quote any more; the overview post itself has no
  `series:` key. Titles are `系列名（NN）：副标题` — the nav/TOC show the part
  after `）：`. New series: add the key to `_data/series.yml` first.
  `tools/migrate-series.py` converted the old hand-written quotes (idempotent).
  - **`/series.html`** (`_plugins/series_pages.rb`, 2026-09-28): one page, one
    tree — learning map → series → posts, Chirpy-categories style, folded
    with native `<details>` (maps open, series closed; `/series.html#<key>` opens
    that series via a small inline script and `:target` highlights it — the
    in-post series quote / TOC link there, 总览 as a second link). Layout
    `series-index`, one `_includes/series-tree-item.html` per series, styles
    `.series-tree` in `less/series.less`, nav entry **Series**. `series.yml`
    entries carry `roadmap:` (`ai-algorithm` / `ai-infra` / `ai-application`,
    keys of `_data/roadmaps.yml`; absent = the 「其他系列」 card), `number:`
    (ordinal inside that map — pure metadata, the L0–L7 layers stay in the
    roadmap posts) and optional `shared_with: [<roadmap>]` (Python / PyTorch /
    Transformer live in the Infra map and are repeated unnumbered under the
    algorithm map). The generator enriches each `site.data.series[key]`
    (`url`, `count`, `status` 完结 when the last post is the
    `-series-recap-and-self-test` one / 连载中 / 即将发布 when nothing is
    published, `posts`) and builds `site.data.series_index`. Counts are what
    the build publishes (future posts are not in `site.posts`); `planned` /
    `body_planned` / `hours` come from scanning `_posts/*.md` front matter
    directly (future files included, recap excluded, 450 字/min over CJK
    chars + ASCII words, code included). **The three roadmap posts' 系列总览
    tables are rendered from this data**: each row is
    `{% include series-row.html key=… layer=… [note=…] [cols=…] %}` (the layer
    stays in the post as content), so 篇数 / 时长 cannot drift again; the
    Infra map's 「合计约 N 小时」 sentence is Liquid too. The hand-written
    hours they replaced (203 h for the Infra main line) were ~3–4× the
    450 字/min rule — almost certainly UTF-8 bytes counted as 字; the
    computed figure (~57 h) is the honest one. A first cut
    with cards + per-series pages + badges on the list pages was dropped the
    same day as 「太复杂了」 — keep this page a plain tree.
  - **Between series** (`_includes/roadmap-box.html`, 2026-10-13): each map's
    reading order is the order of the `series-row.html key="…"` rows in its
    roadmap post (fallback: own `number`, then shared), computed by
    `SeriesPages.link_maps` into `site.data.roadmaps[k].order` and each
    series' `maps` (`index` / `total` / `prev` / `next` keys, own map first).
    Overview posts get a `.series-box.roadmap-box` at the top (map, 第 N / X
    个系列, the map's series, 上一个 / 下一个系列 per map), the same box
    unfolded at the bottom (`series-toc.html`, carries `.series-toc` like the
    article bottom box) and a `.side-series.side-roadmap` block under the
    right-hand OUTLINE panel listing the primary map's series
    (`series-side.html`; both read `overview_meta`, the `site.data.series`
    entry whose `overview` is the page, set by `series-context.html`);
    `series-nav.html`
    adds a 学习地图 line, swaps 上一篇 for 上一个系列 on a series' first post
    and 下一篇 for 下一个系列 on a finished (`status` 完结) series' last post.
    Series whose overview is not published render as grey 即将发布 text
    (`roadmap-series-link.html`), so no link points at a future post.
- **Update-note exception:** when no usable version predates the post (no tag,
  or the only tag is months stale), **or when a newer version differs from the
  one at writing time in a way that matters for the features the post covers**
  (author, 2026-12-01: 「如果新的版本跟原来写作时间的版本在文章中的特性有比较大
  差异，并且很重要，应该采用加更新说明的方式」), the post cites the newer version
  *and* carries a note as the first line of the body (do not just roll the post
  back to the older version; before choosing, read the release notes in between
  and diff the source the post cites — moved files, renamed internals and APIs
  the post does not mention do not count):
  `> **更新 @YYYY-MM-DD**：本文 X 部分基于 vA 刷新；其余源码引用仍以 … 为准。`
  Use it sparingly, list only the projects actually refreshed, and keep one
  version set per project per post — refreshing means re-verifying every claim
  about that project, never mixing two versions in one article.
- The former 14-post `transformer-and-llm` series is split into two:
  `transformer-and-llm` (Infra 04, shared with algorithm L4) is
  《Transformer 原理与实现：从论文到手搓 GPT-2》, posts 01–04 plus its
  recap; `modern-llm-architecture` (Infra 05, shared with algorithm L4) is
  《现代 LLM 结构：从 GPT-2 到今天的演进》, posts 01–10 plus its recap.
  The first series covers GPT-2 structure, the token journey, nanoGPT
  `model.py` and `train.py`. The second begins with the moved config-reading /
  parameter-count material (new 01), then **02 算量/访存/Roofline is the cost
  toolbox shared by the remaining specialized posts** → 03 位置编码 → 04
  Attention/KV → 05 长上下文 → 06 MoE → 07 MTP → 08 投机解码 → 09 多模态 →
  10 浮点格式. The series overviews are not members; retain their original
  overview URLs. The old parameter-count slug redirects to modern 01, while
  the modern overview keeps it as
  `comments_path` to preserve engagement. Every numbered member opens with
  「本篇在系列中的位置」. The former 第三段「通用成本账」 is gone: the old
  量化 post was **deleted and merged** into
  `efficient-inference` 03 (new 第二章 "量化为什么快、什么时候快" + FP8/DeepSeek
  分块 + LLM.int8()) and 05 (KV 量化 numbers); its URL
  `/quantization-speculative-decoding-and-lora.html` is a `redirect_from` on
  the PTQ post. The old 投机解码与 LoRA post is 投机解码 only; its LoRA half
  was folded into `lora` 01/02/03. `llm_cost_07_quant_specdec_lora.py` in the
  labs repo is unchanged (版本号不随文章拆分而变). **Title / URL / content must
  agree** (user rule, 2026-10-11, 「没有商量的余地」): the original combined
  series was renamed into the two titles above; the overview URL remains
  `/transformer-and-llm-for-infra-engineers.html` →
  `/transformer-and-llm-structure-implementation-and-evolution.html` and 12
  moved `/speculative-decoding-and-lora.html` →
  `/speculative-decoding-draft-verify-and-payoff.html`, both with
  `redirect_from` **and `comments_path: <old url>`** — the data key for the
  Discussion (#117's 划线评论 live under the old path), D1 views / 点赞 / 分享 /
  reactions and the dashboard. `comments.html`, `post-meta.html`,
  `post-actions.html`, the list strips and `admin/stats.html` all read
  `page.comments_path | default: page.url`; `dashboard.js` / `feedback-queue.cjs`
  fetch the live page through the redirect stub. Use `comments_path` whenever a
  post with engagement is renamed. When referring to this
  modern series from elsewhere use its new numbers (02 = Roofline, 04 = KV,
  08 = 投机, 09 = 多模态, 10 = 浮点); 「04-07」 for 量化 is stale — point at
  高效推理 03 instead. History: the series started as 8 cost-table posts
  (2026-04-02 … 04-09), grew to 13 then 15 in the 2026-09/10 reorganisations.
  The former
  posts 09–12 (预训练补篇) were split out on reader request (discussion #24)
  into their own series `pretraining` (《预训练：从 tokenizer 到训练配方》,
  overview `2026-04-09-pretraining-from-tokenizer-to-training-recipe.md`,
  posts 01–04 dated 2026-04-10 … 04-13, algorithm roadmap L4 only, not
  shared with the Infra roadmap). Slugs/URLs did not change, only titles and
  `series:`. Cross-references inside the pretraining posts to the cost table
  should name 《现代 LLM 结构》 and use its 01–10 numbering; companion scripts stay
  in `ai-learning-labs/transformer-and-llm` (`llm_cost_09` … `_12`). Keep
  math out of `##`/`###` headings — the sidebar OUTLINE shows raw `\(…\)`.
- **No bare `|` inside inline `$$…$$` in a paragraph** (`|A \cap B|`,
  `\sum |w_i|`, `\mathbb{R}^{|\theta|}`): kramdown turns the whole paragraph
  into a header-less one-row table and the formula is shredded (reader
  reports #33 / #36, 2026-09-14; fixed in 5 posts). Write `\lvert … \rvert` /
  `\lVert … \rVert` (escaped `\|` also survives). Audit:
  `rg -l --multiline '<table>\s*<tbody>' _site --glob '*.html'` after a
  build — the hits should only be old posts with intentional header-less tables.
- Series 09 `rl-post-training-infra` (《RL 后训练基础设施：rollout 与训练如何共享
  一组 GPU》, overview `2026-08-26-rl-post-training-infrastructure.md`, Infra
  roadmap L4 alongside 07/08, promoted from 选修 on 2026-09-14) is complete: overview + 8 posts dated 2026-08-27 … 09-03 (written 09-14, all
  linked from the overview's 章节目录); vLLM was compressed to daily (08-11 … 08-25 — it cannot start
  earlier: its pin vLLM v0.27.1 is tagged 2026-08-11), 平台 and 开源贡献 were
  renumbered 10 / 11 and re-dated to 09-04 … 09-12 and 09-13 … 09-17 to keep
  publication order = reading order (and again to 11 / 12, 09-14 … 09-27, when
  series 10 扩散 was inserted on 2026-09-15).
  verl is the single deep-dive framework (源码线 + 8 卡实践); slime / AReaL appear
  only as 对照 in post 7. Version baseline in the overview: verl v0.9.0, slime v0.3.0, OpenRLHF
  v0.11.0, AReaL paper/docs, vLLM v0.27.1, PyTorch 2.13.0, Megatron Core 0.18.0.
  Only post 1 has a companion script (`ai-learning-labs/rl-post-training-infra/rl_ledger.py`);
  posts 2–8 deliberately have none — the author asked to stop writing
  companion experiments (they cost time and thinned the articles); each post
  ends with a prose 实践建议 instead. Sources were read from shallow clones of
  verl v0.9.0 / vLLM v0.27.1 / slime v0.3.0 / AReaL; cite paths + function
  names, never line numbers. Overview posts that link to future-dated posts
  fail lychee until those dates — build locally with `--future` to check.
- Series 10 `diffusion-inference-infra` (《扩散模型推理基础设施：从一次去噪到一个生成服务》,
  overview `2026-09-04-diffusion-model-inference-infrastructure.md`, Infra
  roadmap **L4 alongside 07/08/09** — promoted from the planned 选修 on
  2026-09-15 with the same argument as 09: the workload is mainstream now
  that SGLang and vLLM both ship diffusion serving, and it is the other half
  of the inference mainline) is complete: overview + 9 posts dated 09-05 …
  09-13 (written 09-15). To keep publication order = reading order, 平台 and
  开源贡献 were renumbered again to **11 / 12** and re-dated +10 days to
  09-14 … 09-22 and 09-23 … 09-27 (ten already-live posts went offline for up
  to 12 days — accepted by the author). 开源贡献 stays 横切 (贡献者路径), not
  选修; the only 选修 left is ML 编译器. No single deep-dive framework
  (author's choice): mechanisms first, each post ends with an 「实现对照」
  table over SGLang Diffusion v0.5.19
  (`../sglang-v0.5.19/python/sglang/multimodal_gen/`), vLLM-Omni v0.28.0
  (`../vllm-omni-v0.28.0/vllm_omni/diffusion/`), xDiT commit `07572e7`
  (2026-09-02, the last commit before the overview's date; checked out in
  `../xDiT`, the project has no tags) and diffusers v0.40.0
  (`../diffusers-v0.40.0`); post 8 walks one request through all three. Only
  post 1 has a lab (`ai-learning-labs/diffusion-inference-infra/diffusion_ledger.py`,
  stdlib); FLOPs use `P_tok` (parameters a token actually passes: FLUX 6.45B of
  11.9B), MFU 0.45 default (xDiT measured eager 0.31 / compile 0.49). Inline
  math must be `$$…$$` (kramdown turns it into `\(…\)`; single `$` is literal —
  the first draft of this series had 660 of them). Literal prices are `\$2.5`.
  When a whole series is drafted first, give the drafts a provisional `date:`
  (drafts have no filename date, so the series nav would otherwise order by
  mtime) and preview with `jekyll build --drafts --future -d /tmp/_site_drafts`
  + a static server + `SITE=… node tools/check-render.cjs`; remove `date:` on
  publish.
- Deck `slides/2026-09-30-english-for-programmers.md`
  (《程序员的英语：从六级到海外工作生活》, `/slides/english-for-programmers.html`,
  **standalone — no `series:`**, listed under 其他 on `/slides/`): a
  programmer-facing English study guide, 20 slides, **no first person** (the
  author asked for it: not 「我的计划」 but a guide), little methodology, one
  practical method per skill plus an Android / iPhone resource table per
  skill and a one-page 「一页带走」 summary. It started as an eleven-post
  `english-for-going-abroad` series in `_drafts/` (2026-09-29, swept into
  the slides commits `d96765d` / `8d69f18`); the user read it and asked for a
  deck instead, so the drafts and the `series.yml` key were removed on
  2026-09-30 — the long form is in git history if a post is ever wanted.
  Baseline facts used: CET-6 ≈ CSE 6 ≈ IELTS 6.0 ≈ CEFR B2 下沿 (NEEA /
  British Council linking, 2018); Cambridge ~200 guided hours per CEFR
  level; the exam table (fees, TOEFL 2026 1–6 scale, Duolingo not for visas,
  TOEFL not for UK visas) is dated 2026-09 in the notes — re-check before
  quoting. Apps named (kept to one per slot): 每日英语听力, Pocket Casts /
  小宇宙, BBC Learning English, AnkiDroid / AnkiMobile, 欧路词典, ChatGPT /
  Gemini voice, italki (Cambly), ELSA (optional), The Guardian, Kindle, IELTS
  Prep / IELTS by IDP.
- Series `coding-interview` (《面试手撕代码：从 LeetCode 中等题到 Transformer 组件》,
  overview `2025-12-01-coding-interview.md`, **not part of any roadmap** —
  the author wanted it kept out of the full-stack map; only the overview's
  last paragraph points to the maps) is complete: overview + 19 posts dated
  **2025-12-02 … 12-20**, i.e. before the roadmaps, so the 2026 timeline is
  untouched (written 2026-09-15). 01–13 are LeetCode-medium pattern posts
  (每篇：识别信号 → 模板 → 3–5 主讲题逐题推演 → 变式追问 → 两种语言的坑 →
  题单 → 自测; DP 11/12 marked 可选), 14–19 are AI-role 手撕 (attention,
  Transformer block + backprop, tokenizer + decoding, losses + training
  algorithms, classical ML + metrics, Infra concurrency/systems). Main
  problems were picked by scoring 高频 / 模板代表性 / follow-up 空间 (table in
  `ai-learning-labs/coding-interview/README.md`); problem statements are
  paraphrased, never copied. Every algorithm snippet is Python **and** Java
  in one `<div class="code-tabs" markdown="1">` (Infra post: Python + C++);
  the code is copied verbatim from the labs, which all have tests
  (`python/` unittest, `java/` `make test` with `-ea`, `ai/*.py --check`
  against torch, `infra/` `make run`). Java is formatted with
  google-java-format `--aosp` (4-space indent, one statement per line,
  blank line between members) — both the labs files and every `java`
  fence in the posts (wrap a fence in `class __W { … }`, format, unwrap,
  dedent 4; a fence containing `...` pseudo-code is hand-formatted the same
  way). Never write `{ a; b; }` one-liners. Version rule for a 2025-12 date:
  Python 3.12 / Java 21 syntax / NumPy 2 / PyTorch 2.5 only; the overview
  and posts 14–19 link forward to 2026 series and therefore carry
  `updated: 2026-09-15`. Mermaid: fan-outs (one node → 4+ children) get
  squeezed at 755 px — write DFS traces as vertical chains, and use
  `flowchart LR` only for a tree whose leaves should stack vertically.
- `code-tabs` (added for that series, `js/code-tabs.js` loaded after
  `code-copy.js`): direct `.highlighter-rouge` children of `.code-tabs` become
  panels labelled from `language-xxx`; the choice is page-wide and persisted
  in `localStorage["code-tab-lang"]`; groups lacking the preferred language
  show their first panel; no-JS stacks the panels with a language label
  (`less/extras.less` `.code-tabs`);
  `wechat-export.js` flattens groups into labelled blocks. Highlight
  comments anchored in a hidden panel simply stay hidden until that tab is
  chosen — no special handling. **File tabs** (2026-11-22, C++ layout post:
  「改成多个文件（tab）页面的代码块形式」): `data-labels="a.h|a.cpp|main.cpp"`
  on the div names the tabs itself (one label per panel, for the files of a
  small project in one language); such a group switches on its own (not
  page-wide, not remembered), its bar wraps, and each fence still carries
  its own `title=`.
- Line numbers (`_plugins/code_lines.rb`, `:documents, :post_render` on
  posts): every `<pre><code>` line becomes `<span class="line">` (Rouge spans
  that cross lines are closed and reopened, textContent unchanged) and the
  `<pre>` gets `data-lines="N"`; blocks that show numbers get `pre.lineno`
  (+ `lineno-3` / `lineno-4` for 100+ / 1000+ lines, gutter width). Default:
  every fence with >= 2 lines, ```text and untyped ones included (since
  2026-09-30; a 文本块 reads like a 代码块, 「第 N 行」 works for output too). Per
  block: IAL on the line before the fence, `{:.lineno}` forces (one-liners),
  `{:.no-lineno}` hides (ASCII art whose left edge matters).
  The numbers are CSS counters (`less/theme-overrides.less`, `.line::before`,
  sticky so they stay while a long line scrolls), so they are never text:
  copy, 划线 quotes, the search index and the WeChat export do not see them.
  Not Rouge's `line_numbers`: global, table layout, numbers in innerText,
  and ~70 % of the fences never reach Rouge. Mermaid sources are skipped.
  Prose that refers to lines by number now has something to point at;
  `第 N 行` is still plain text (no auto-linking — it also means table rows).
- Code refs (same plugin, `js/code-refs.js`, styles next to the lineno rules):
  the Code Hike "code mentions" model. In the fence, a comment line **of its
  own** `# !ref name` (`+N` covers N more lines; `//` `--` `;` `%` `/* */`
  `<!-- -->` all work, name `[A-Za-z][\w-]*`) is *dropped* from the output —
  not counted, not copied, not indexed — and the next line(s) become
  `span.line.ref-line[data-ref=name]`, the first one with `id=name`. In the
  prose, a plain kramdown link `[text](#name)` becomes
  `a.code-ref[data-ref][data-line=N]`. A block with refs always shows line
  numbers: the blue gutter number *is* the marker. JS: hover a prose ref →
  lines `.is-active`; click → scroll (nav offset) + flash, `pushState`;
  hover / tap the gutter (x-coordinate test against the `::before` width, the
  pseudo-element cannot take events) → the ref's paragraph in the shared
  `InlinePopover` with the ref `<mark>`ed and a 「查看说明」 jump. Without JS
  it is an anchor jump with `.line:target`. `wechat-export.js` appends
  「（第 N 行）」. Names are per post; a name used in several blocks
  (code-tabs panels) gets its id on the first only, JS picks the visible
  panel. `!ref` never linked → build warning; link to a missing ref → lychee
  fails `npm run check`. A directive inside a multi-line string / block
  comment (a Rouge span still open at the line start) is left as text;
  `{:.no-refs}` on a block keeps directives verbatim (the memo shows the
  syntax that way). Trailing-comment form (`x = 1  # !ref a`) is deliberately
  unsupported — stripping half a Rouge span is not worth it. Also keep the
  line *before* a column-0 `# !ref` free of a trailing `# comment`: Rouge
  merges consecutive comment lines into one token, so the directive
  disappears and lychee fails on the missing fragment (an indented `# !ref`
  is safe). The 34 posts
  that explain code with ①②③ in comments keep working as plain text; new
  posts should use `!ref` when a paragraph explains specific lines.
- Companion code lives in `../ai-learning-labs` (git repo, pushed by the
  user). Its `.venv/` (Python 3.12 via `~/.local/bin/python3.12`, torch CPU,
  numpy, tiktoken, tokenizers) is gitignored; recreate with
  `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
  Every script writes its full run to `<series>/expected/<script>.txt`; the
  article quotes those numbers, so re-run and refresh `expected/` when a
  script changes. SVG figures for posts are generated by
  `transformer-and-llm/tools/gen_*_svg.py` into `img/in-post/` here; eyeball
  them with `qlmanage -t -s 1480 -o /tmp <svg>` (renders to `/tmp/<name>.png`).
  **Distributed toys without a GPU**: `torch.distributed` with the `gloo`
  backend + `mp.spawn(…, nprocs=4)` runs real all-reduce / reduce-scatter /
  all-gather / all-to-all / isend-recv between 4 CPU processes (~1–2 s a
  spawn). `large-scale-training/02_parallelism_toys.py` (2026-09-21, for the
  并行篇 after reader #74 asked to cross-pollinate with vLLM Multi-GPU, then 08, now 07) does ZeRO /
  TP (f, g as `autograd.Function`) / Ring Attention / GPipe / EP (all-to-all
  whose backward is the split-swapped all-to-all) this way and checks each
  against a single-process reference; the article's 「亲手验证」 blocks quote
  its `expected/`. Use the same pattern for any future 通信 / 并行 toy
  instead of pseudo-code.
- Series `post-training` (《后训练：从 SFT 到可验证奖励》, overview
  `2026-04-15-post-training-from-sft-to-verifiable-rewards.md`, 8 posts dated
  2026-04-16 … 04-23, algorithm roadmap L5): organised around the RLHF 三件套
  (策略 / 奖励 / 参考); post 3 = 在线 RL, post 4 = 离线 RL (DPO family), post 6 =
  Agent RL. Only post 1 has a run lab with measured numbers; posts 2–8 are
  推导 → 算账 → 公开配方 with a "动手" section giving a `trl` skeleton and the
  curves to watch — they cite no unrun numbers (the overview labels these
  "动手（建议）"). Keep it that way unless a lab is actually run. Depth
  baseline for all L4/L5 posts is the original 04 series (~35K+ chars: every
  section has derivation with intermediate steps, a real-model account, the
  common misconception, and the public-recipe form). Labs in
  `../ai-learning-labs/post-training/` use `trl` on
  Qwen2.5-0.5B/1.5B; run them on MPS (`ptlab.device()`), ~5 s per 4×512 step
  for a 0.5B full fine-tune, and with `HF_HUB_OFFLINE=1` after the first
  download (anonymous Hub requests have hung for minutes). Python stdout is
  block-buffered when redirected — the `expected/*.txt` only appears at exit.
  Future-dated posts need `jekyll serve --future --port 4001 -d /tmp/_site4001`
  + `SITE=http://localhost:4001 node tools/check-render.cjs <slug>` to verify.
- Series `efficient-inference` (《高效推理与压缩（算法侧）》, L6, 6 posts) and
  `multimodal` (《多模态：从视觉编码器到扩散模型》, L7, 9 posts + recap NN=10),
  plus the 横切 导读 `experimental-methodology-for-ai-algorithm-engineers`,
  complete the algorithm roadmap (written 2026-09-14; L6 has no labs — same
  "动手（建议）" rule as post-training 2–8, numbers from papers / tech reports
  only). L6 builds on 04-06 (Roofline) / 04-12 (投机解码的账) and 04-08/04-09 (KV) and
  must not re-derive them (量化的 Roofline 账 now lives *in* L6-03 itself);
  L7 builds on 04-13 (多模态成本) and L3-05 (ViT). Both
  series link to 04 / L5 posts by design — the "series are independent" rule
  below applies to the Infra series, whereas algorithm-map series cite each
  other through the map's layer structure. Time anchors: nothing later than
  2025 (posts are dated Apr–May 2026); model refs go up to Qwen2.5-VL / Gemma 3
  / BAGEL / gpt-oss.
  **L7 was expanded 2026-09-21 (reader #67 「太简略，要图文并茂、有实际例子」) to
  the L2 depth standard**: 语音 and 扩散 each split into 上 / 下 (the 上 keeps
  the old slug, the 下 is a new file on the same date with `date: … 20:00:00
  +0800` — 05-06 `speech-understanding-generation-and-full-duplex`, 05-07
  `score-matching-flow-matching-and-classifier-free-guidance`; recap moved to
  NN=10; roadmaps say 9 篇 / 7h). Every body post now has a CPU toy in
  `ai-learning-labs/multimodal/NN_*.py` (numbers / figures in the post come
  from `expected/` and `out/`, copied to `img/in-post/multimodal-NN-*.svg`;
  `_plot.save` rasterizes scatter / quiver so a 4000-point plot stays ~100 KB);
  the 「动手（建议）」 sections stay for real-model reproduction on a GPU. 06 /
  07 / 08 share `_diffusion_toy.py` (two-moons data, MLP, DDPM schedule) and 07
  / 08 load the model 06 saves to `out/06_ddpm_model.pt`. Honest toy results
  are kept as teaching points (flow-matching trajectories are *curvier* than
  DDIM before reflow, 0.49 vs 0.74; a count-based next-token model produces
  half-recognizable digits).
- Series `hf-source-reading` (《读 Hugging Face 源码：从 from_pretrained 到 GRPO 的
  loss》, overview `2026-05-21-reading-hugging-face-source-code.md`, 4 posts dated
  2026-05-22 … 05-25 + recap NN=05 at 05-25 20:00, algorithm roadmap L4–L5
  深入篇, `number: 7` — efficient-inference / multimodal moved to 8 / 9): reads
  transformers 5.17.0 / tokenizers 0.23.2 / datasets 5.0.1 / peft 0.21.0 / trl
  1.13.0 along the six lines of 工具箱 05 (written 2026-09-30 for Discussion #50
  / #122; originally future-dated 12-06 … 12-09, re-dated into the map the same
  day). Those versions post-date the post dates, so the overview and every
  body post open with a `> **更新 @2026-09-30**：本文对着 …` note instead of a
  版本说明 — keep that form when refreshing. Cite file paths + class / function
  names, never line numbers. Companion scripts are referenced as
  `ai-learning-labs/hf-source-reading/`.
- Series `lora` (《LoRA 专题：SFT 的默认微调方式》, overview
  `2026-05-26-lora-for-sft-from-low-rank-hypothesis-to-serving.md`, 3 posts dated
  2026-05-27 … 05-29 + recap NN=04 at 05-29 20:00, algorithm roadmap L5 专题,
  `number: 8` — efficient-inference / multimodal moved to 9 / 10): written
  2026-09-30 for Discussion #100 / #125 (user chose "独立小系列，介绍全面"). Same
  `> **更新 @2026-09-30**` opening note as hf-source-reading (peft 0.21.1 / trl
  1.14.1 / transformers 5.17.0 / bitsandbytes 0.50.2). Every number comes from
  `ai-learning-labs/lora/{01_low_rank,02_knobs,03_deploy}.py` run on an 8-thread
  CPU with Qwen2.5-0.5B + no_robots, same 80-step recipe as
  `post-training/01_sft.py` (base 2.4936 / 2.8748, full FT 2.3924 / +0.0213 —
  identical to the author's MPS run). 02_knobs writes `out/knobs.json`; the SVG
  charts under `img/in-post/lora-*.svg` are plotted from it. The six older
  LoRA passages (L0 03 §六, 工具箱 05 §四.2, L4 12 §五, 后训练 01 §五.2, HF 源码 04
  §三, vLLM 09 §二) each open with a one-line pointer to the series — keep them
  as summaries, do not grow them.
- Series `deep-dive-into-vllm` (《大模型推理系统揭秘》, 08-11 overview, 01–14 at
  08-12 … 08-25 — 14 = vLLM vs SGLang at 08-25 12:00 — recap NN=15 at 08-25 20:00; see
  「Post 14 dissolved」 below) was re-ordered on 2026-10-01 so the
  body follows the overview's stated 主线 (… → 多卡与集群扩展 → 模型、请求与硬件适配
  → …): PD 分离 moved 12 → 09 (08-20), 模型适配 / 请求形态 / 硬件解耦 shifted to
  10 / 11 / 12 (08-21 … 08-23). Slugs are unchanged; only filenames, dates,
  title NN, in-text 第 X 篇 references, the recap, the deck and the two LoRA
  pointers were touched. The overview now has a 主线 Mermaid + 八段表 and a
  问题 → 篇 reading guide — keep them in sync if posts move again.
  **Restructured again 2026-11-12** (author's 划线评论 on the overview: 「投机解码在第六章
  执行效率已经有介绍，是不是有重叠？……第七章是关于变化还是性能？」). Rule that
  decided it: **does it change the output?** Speculative decoding is lossless
  (rejection sampling keeps the distribution), so it is performance and lives
  entirely in 06 §六「能不能少跑几轮模型？—— 投机解码」 (§五 until 2026-11-13, when the translation layer became §二) (principle, Proposer
  family, scheduler budget / KV lookahead / rollback, model runner K+1,
  RejectionSampler, cost). Sampling params + structured output change *what*
  is output, so the old 07 became a 「输出在变」 post in the 变化 segment. New
  order: 01–06 · 07 Multi-GPU (08-18) · 08 PD (08-19) · 09 输入：请求形态
  multi-LoRA / 多模态 (08-20) · 10 输出：采样参数与结构化输出 (08-21) · 11 模型适配
  (08-22) · 12 硬件 (08-23) · 13–16 unchanged (since 2026-11-13: 13–15). The 变化 segment is ordered by
  granularity: request-level first (09 input, 10 output — every request in a
  batch may differ, handled per request), then deployment-level (11 model,
  12 hardware — fixed when an instance starts, isolated at interfaces); 09
  uses `SupportsLoRA` / `SupportsMultiModal` and explains them in place with a
  forward pointer to 11. 01's 表 4 lists four 横切约束 (输入 9 / 输出 10 /
  模型 11 / 硬件 12). Old→new: 07→10 (anything about speculative decoding →
  06, link `/gpu-execution-kernels-and-graphs.html#六能不能少跑几轮模型-投机解码`),
  08→07, 09→08, 10→11, 11→09. The output post's slug changed to
  `/output-changes-sampling-and-structured-output.html` with `redirect_from`
  + `comments_path: /decoding-extensions-sampling-speculative-and-structured-output.html`;
  the other slugs are unchanged. Cross-series pointers updated: LoRA 01 / 03 /
  recap → 第九篇, 大规模训练 02 → 第七篇, 高效推理总纲 → 第六篇.
  **Version plan (author, 2026-11-12)**: stay on v0.27.1 for now. Model Runner
  V2 became the default in v0.29.0 and V1 (`gpu_model_runner.py`) is deprecated
  but still present in v0.32.0, so 03 / 06 / 10 carry a
  `> **版本提示 @2026-11-12**` line under the NOTE, and the overview's 版本与硬件基线
  lists the other relevant changes up to v0.32.0 (two waiting queues v0.31,
  deterministic `NONE_HASH` v0.29, FlashInfer all-reduce default v0.29,
  `max_num_batched_tokens` 16384 v0.28, Medusa / old Ray executor removed in
  v0.33 rc). Upgrade the whole series in one pass once V1 is actually removed
  (est. 5–7 days: 03's ModelRunner section and request-flow zoom, 04 §五.5, 06 §二 and 10 rewritten on V2, the rest light edits, each post
  gets the `> **更新 @…**` note per the version rule).
  **Post 14 dissolved 2026-11-13** (author): the standalone 「回到源码：一次请求在
  vLLM 内部的真实旅程」 (`source-code-request-walkthrough`) was deleted and its
  content moved to where each concept is taught (locations as of the 2026-11-13
  restructure of 03) — 四个域 + 两把钥匙 (one Mermaid for the scheduler side,
  one for the Worker side) → 03 §二.3 「核心数据对象：四个域」 (§二 is now 总图 →
  1. 两个面 → 2. 四类核心组件 2.1–2.4 → 3. 四个域), the 调用链 → 03 §六.1's
  「放大：同一条生命周期，落到组件和关键方法上」 subsection, the per-process
  调用栈 → 04 §五.5 (EngineCoreProc 的三个线程与 `step()`) / 06 §二.4 (Worker
  的常驻循环) / 10 §六.1 (API Server 的协程), the 四阶段源码位置 and CPU / GPU
  时序 → 06 §二.3, Python 怎样调到 kernel → 06 §二.5, the 翻译层
  (`SchedulerOutput` → `InputBatch` / `slot_mapping` / `block_table`) → 06 §二
  (06's chapters shifted: Kernel Launch 三, HBM 四, 低精度 五, 投机解码 六),
  `RequestStatus` 状态机 → 04 §六.2, 各环节耗时量级 (Llama-2-7B / A100) + 五笔账
  → recap §三.1 「一个请求的五笔账与各环节耗时量级」 (its 自测 5 became recap C8).
  **The old URL deliberately has no redirect** (author: 不要给 14 的旧 URL 做跳转;
  it had no Discussion, so no `comments_path` either) — every link to it was
  rewritten to the new location; never link `/source-code-request-walkthrough.html`.
  The deck's 14 slide became sub-slides under 03 (四个域, 控制面开销时间线, 调用链)
  and 06 (翻译层) plus a 五笔账 slide. Numbering now: 01–14 body (14 = vLLM vs
  SGLang), recap NN=15; the overview's 主线 has 七段 (no 源码落地 segment).
  Instead of a standalone walkthrough, posts carry per-post 「本章源码导航」
  tables (08 has one). Decision 2026-11-13: **03 是鸟瞰，函数级源码细节放在各机制篇，
  03 只留文末折叠的源码导航** — anchors into 03 are `#3-核心数据对象四个域`,
  `#24-executorworker-与-modelrunner模型执行的设备抽象` and
  `#放大同一条生命周期落到组件和关键方法上` (the old `#5-…四个域` /
  `#2-下钻到函数…` ids no longer exist).
  Additions 2026-11-13: 02 §五 从症状到参数 (22-parameter table with v0.27.1
  defaults, symptom table, 排查顺序图, the token-budget / `max_num_seqs` trade-off
  numbers) and §六 `/metrics` (name mapping, four 口径差异 vs `vllm bench`, no
  server-side Goodput, 8-panel PromQL, alerts; `--swap-space` and
  `vllm:gpu_cache_usage_perc` are gone in v0.27.1); 05 §四 Prefix Cache, §五
  混合 KV (Gemma-3-27B 7 groups, 32K 15.5 → 2.98 GiB), §六.3 KV 量化 (FP8 block
  pool 81,920 → 163,840); 09 §二 从 messages 到 token id (chat template, 232 / 132
  token example, five template-mismatch failures); 10 §六 输出解析 (reasoning /
  tool parsers in the API Server, `tool_choice` → structural tag); 11 rewritten
  around figures and tables (change × layer matrix, `Supports*` protocols, 10-step
  验收阶梯; MTP rollback = only `num_computed_tokens`; `WeightsMapper` /
  `AutoWeightsLoader`, `LinearMethodBase`). The overview's 分章导读 / q-footnotes,
  the recap and the deck were synced the same day; the deck's new diagrams are
  simplified or re-oriented copies (20 px Mermaid text on a 1203 × 470 cap, see
  the check-render `smalltext` rule), with the dropped detail in the notes.
- Post dates encode the reading order of the three roadmaps and were re-dated
  on 2026-09-14 (permalinks are `/:title.html`, so dates are free to move):
  01-01 《AI 全栈学习地图》(overview of the three, pinned) → 01-02 算法地图 →
  01-03 Infra 地图 → 01-04 应用地图 → 算法 L0 数学 (01-07 overview, 01-08 … 01-15,
  series `math-for-ai`) → L1 工具箱 (01-16 overview, 01-17 … 01-22,
  `algorithm-tooling`; 01-17 Python 使用层 was added 2026-09-15 and everything
  up to 01-30 shifted a day) → Infra 01 Python (01-23 … 01-30, shared: L1 深入篇) →
  Infra 02 C++ (02-02 … 02-15) → Infra 03 PyTorch (02-16 … 02-26, shared: L1
  深入篇) → L2 经典机器学习 (02-27 overview, 02-28 … 03-09, `classical-ml`; expanded
  from 6 to 10 body posts on 2026-09-21 — see below) →
  L3 (03-23 … 03-29) → Infra 04 Transformer 原理与实现 + Infra 05 现代 LLM 结构
  (both shared with algorithm L4)
  → 后训练 (04-15 … 04-23) → 横切 实验方法论 (04-24, one 导读) → L6
  高效推理与压缩 (04-25 overview, 04-26 … 05-01) → L7 多模态 (05-02 overview,
  05-03 … 05-09, two same-day 下篇 at 20:00, recap 05-09 20:00) → Infra 06–11 (GPU Kernel was moved from 05-06…05-30 to
  05-10 … 05-20 on 2026-09-14 to make room) → 读 Hugging Face 源码 (05-21 overview,
  05-22 … 05-25, algorithm L4–L5 深入篇, `hf-source-reading`) → LoRA 专题 (05-26 overview,
  05-27 … 05-29, recap 05-29 20:00, algorithm L5 专题, `lora`; 通信 starts 06-01 unchanged) → 08
  大规模训练 (07-13 … 07-29) → 09 vLLM (08-11 … 08-25, daily) → 10 RL 后训练基础设施
  (08-26 overview, posts 08-27 … 09-03) → 11 扩散模型推理基础设施 (09-04 overview,
  posts 09-05 … 09-13) → 12 平台 (09-14 … 09-22) → 13 开源贡献 (09-23 … 09-27).
  Keep a series contiguous (daily posts are fine); do not interleave two maps'
  series except at the shared 01 / 03 / 04 series. The three L0–L2 series were
  expanded from three 导读 on 2026-09-14 after reader feedback (overviews keep
  the old URLs `/math-for-ai-algorithm-engineers.html`,
  `/tooling-for-ai-algorithm-engineers.html`,
  `/classical-machine-learning-in-the-llm-era.html`); they target readers who
  can program but have forgotten university maths — every concept is defined,
  every claim gets a number from a real model, each post ends with 自测. L1 and
  L2 posts have one CPU script each in `ai-learning-labs/algorithm-tooling/`
  and `classical-ml/` (numbers in the posts come from `expected/`); L0 has
  none. L1 does not teach Python itself — Infra 01 / 03 are its 深入篇.
- **Split posts (2026-09-21, reader #14 / #52 / #56 「太长」)**: Infra 01 Python
  post 1 → 上 `python-execution-model-scopes-imports-and-exceptions` (执行模型 · 作用域 ·
  导入 · 异常) + 下 `python-object-model-protocols-decorators-and-generators`
  (对象模型 · 协议 · 装饰器 · 生成器 · 上下文 · 完整追踪, same day 20:00); post 2 →
  上 `python-type-expression-and-the-typing-toolbox` (§二 类型表达 + typing 速查表) +
  中 `python-type-information-distribution-and-consumption` (存根 / mypy / 运行时读注解,
  12:00) + 下 `python-data-contract-design-dataclass-pydantic-and-settings` (数据契约,
  20:00); Infra 02 C++ post 1 → 上 `cpp-compilation-model-from-cpp-to-shared-object` (四阶段 ·
  翻译单元 · ODR · 符号 · 动态链接 · 实践一) + 下
  `cpp-project-layout-namespaces-libraries-and-cmake` (命名空间 · 库分层 · CMake ·
  mini-c10 · 建议, 20:00). Series 讲 numbering is unchanged (titles say 「01 上 / 01 下」,
  「02 上 / 中 / 下」; recaps still say 第一篇 / 第二篇 and link all parts); slugs follow
  the content (the user: 「slug 要跟标题一致，没有不能变的」) — the three old slugs are
  `redirect_from:` on the 上篇 files; the giscus threads stayed on the old
  pathnames (#14 / #52 / #56 were answered there). The split
  was a pure move: chapters renumbered, 「第X章」 references rewritten to
  `[上篇第N章](/slug.html#anchor)` across parts (helper `/tmp/split_lib.py` at the
  time — kramdown ids = strip backticks and punctuation, spaces → `-`, lowercase),
  each part got its own 总览 / 小结 / 自测 / 下一篇; body text untouched. Roadmap
  counts: Python 7 → 9, C++ 8 → 9, Infra total 102 → 105 (hours unchanged).
  **Python series renumbered 2026-11-18** (author, Discussions #354 / #355:
  「每个章节都很独立……拆分一下比较好」「全系列重排成连续的 01、02、03…」
  「不需要考虑历史兼容性问题」): the two 01 posts became six, all dated
  2026-01-24 (08:00 … 20:00) — 01 `python-execution-model-code-objects-functions-and-frames`,
  02 `python-scopes-and-closures`, 03 `python-modules-and-the-import-system`,
  04 `python-exceptions-and-failure-propagation`, 05 `python-object-model-and-protocols`,
  06 `python-decorators-generators-and-context-managers` — the rest are 07–14 and
  the recap is 15; titles carry no 上 / 下 and the series no longer speaks of 「讲」
  (overview / recap / deck group the 14 posts into seven 部分). The two old URLs
  were dropped with **no** `redirect_from` / `comments_path`, on the author's
  instruction. Split rule used: one post answers one question a reader arrives
  with; mechanisms that cannot be explained apart stay together; dependencies
  point only to earlier posts; length is a result, not a criterion. Posts 01–04
  were single chapters, so their `###` sections were promoted to `##` chapters.
  **L2 was expanded 2026-09-21** after reader feedback (#58 / #59 「整个系列
  太走马观花」): 6 → 10 body posts (01 什么是学习 · 02 线性回归 (new,
  `linear-regression-least-squares-ridge-and-lasso`) · 03 逻辑回归与奖励模型
  (old `linear-and-logistic-regression-…` slug kept) · 04 三个基础分类器 (old
  `a-family-of-classifiers-…` slug kept) · 05 SVM 与核方法 (new) · 06 集成 (new,
  `ensembles-random-forest-and-gradient-boosting`) · 07 聚类 (old
  `unsupervised-learning-…` slug kept) · 08 降维 (new,
  `dimensionality-reduction-pca-svd-tsne-and-umap`) · 09 去重 · 10 评估; recap
  NN=11 at 03-09 20:00). Slugs with giscus discussions were never renamed.
  The depth standard the user set for this series (and asked for series-wide):
  「小白能看懂」 — every mechanism goes 具体小例子 → 图 → 逐符号公式 → 10–40
  行手写实现（带 ①②③ 行标、与 scikit-learn 对数、贴真实输出）→ 在 LLM 里哪出现.
  Second pass (user: 「务必以小白不需要借助其他资料就可以看懂为目标」) added
  two more rules that apply to every expanded series: (a) a prerequisite the
  post relies on (导数、梯度、转置、特征值、期望、方差、似然、标准误、hash …)
  is explained **in place the first time it is used** — a sentence or a
  `tip:` — never 「见 L0 第 N 篇」 (cross-series pointers are fine only for
  *further* reading); (b) every formula gets a **hand-checkable example with
  3–10 numbers** (a table the reader can redo on paper) *before* the code
  runs it on real data, and the same toy numbers are reused across the post
  where possible (02 uses the 3 points (1,3)(2,5)(3,8) from 残差 through
  正规方程 to Ridge). Verify toy numbers with a one-off NumPy run.
  Every number and every figure comes from `ai-learning-labs/classical-ml/NN_*.py`
  (figures are matplotlib SVGs written by `_plot.py` — Heiti SC, `svg.fonttype
  none`, 7.6 in wide, constrained layout — copied to `img/in-post/classical-ml-NN-*.svg`;
  keep scatter plots subsampled so an SVG stays under ~150 KB). Posts 07 / 08 / 09
  use a 78-sentence corpus embedded with the locally cached Qwen2.5-0.5B
  (`_sentences.py`, `HF_HUB_OFFLINE=1`). When
  other posts cite these layers, write 「L0 数学系列第 N 篇」 etc., never
  「L0 导读第 N 章」 (the 导读 chapters no longer exist). Roadmaps link forward to series published later —
  that is the established convention. Series 收尾篇 must NOT carry a
  hand-written 「系列目录」: the layout generates it from `series:`.
- **Cross-post pointers name the thing, never a coordinate** (reader
  feedback 2026-09-30, Discussion #50: 「L0 第五篇第七章的东西……太难记了」).
  「L0 第五篇第七章」 / 「第三篇第四章」 means nothing to a reader; write the
  series + post + chapter by *name* — 《算法工程师的数学》的《从最大似然到交叉熵》
  第七章 "softmax" — or link the post directly, or drop the pointer and say
  the thing in place (one sentence per term is usually cheaper than the
  pointer). Within a post, 「本文第六章」 is fine.
- **Code a paragraph explains line by line: one statement per line, `!ref`
  marks** (reader feedback 2026-09-30, Discussions #50 / #114). No
  `opt.step(); sched.step(); opt.zero_grad()` on one line and no
  `if …: f()` one-liners when the prose refers to the parts separately —
  split them so each step has its own gutter number. No blank first / last
  line inside the fence. Mark the lines with `# !ref name` and link from the
  prose with `[说明](#name)` (the code-refs mechanism above) instead of
  trailing `# ①` markers plus a table that maps ① to a sentence.
- **Application-roadmap series** (started 2026-09-16; the map
  `2026-01-04-ai-application-engineer-learning-roadmap.md` lists them in
  「已有的文章与系列」, one series per layer L1 → L7, dates continue after the
  Infra series: 09-28 onwards, contiguous, no interleaving). Rules that differ
  from the Infra series: **no labs** — every body post ends with a prose
  「实践建议」 section before 本文小结 (the author asked for practicality and
  real industry cases instead); numbers come from vendor docs / pricing pages,
  papers, court records and news reports, each dated. Version rule applies to
  API fields, model names and prices: cite only what was public before the
  post's date and label prices 「2026 年 9 月价目页」. Literal prices in prose
  are `\$10 / \$50` (escaped, outside math); formulas stay in `$$…$$`. Cross
  links between application series and other series are allowed via
  *overviews and maps only*. Series 01 `model-as-component`
  (《模型作为组件：契约、失效模式与选型》, overview
  `2026-09-28-model-as-a-component.md`, posts 09-29 … 10-04, recap
  `2026-10-04-model-as-component-series-recap-and-self-test.md`) is the
  template: intro with `[^q0–3]`, `## 一、总览` (table + one Mermaid where the
  structure is real: where failure modes enter a request, the tool-call
  sequence, a reasoning turn, the latency timeline, the client checkpoints),
  body chapters each with 机制 / 证据 / 检测 / 应对所在的层, `## 实践建议`,
  本文小结, 自测 (5), 下一篇, footnotes. Baseline facts used there (Sept 2026):
  OpenAI GPT-6 Astra (09-03) / GPT-5.6 Sol · Terra · Luna (07-09), Responses
  API recommended, Assistants API closed 08-26, Agents API beta 09-10;
  Anthropic Fable 5.1 (09-01) / Opus 5 (07-24) / Sonnet 5 (06-30, new
  tokenizer +30 %, sampling params → 400) / Haiku 4.5; Gemini 3.8 Flash
  (09-02), Interactions API GA 06, `outputs → steps` 05-26 / 06-08; DeepSeek
  V4.1 Flash (09-10, MIT), V4-Pro routed to it from 09-14, peak/off-peak
  pricing. All seven application series landed 2026-09-16 (dates run daily,
  overview → body → recap on the last body day at 20:00):
  02 `context-engineering` 10-05 … 10-11 (6 body: 七层解剖、模式 vs 措辞、
  结构化输出与约束解码、预算与卸载 / 清理 / 压缩、prompt caching 与排列、
  prompt 当代码管 + AGENTS.md / SKILL.md + 上下文 vs 检索);
  03 `retrieval-and-knowledge` 10-12 … 10-19 (7 body: 进上下文还是进权重、
  三类检索 + coding agent 的 grep / 索引分歧、解析与分块、索引 / 混合 / rerank、
  流水线到 agentic、SQL / 本体 / GraphRAG、评测与运营);
  04 `agent-and-harness` 10-20 … 10-29 (9 body: 最小循环、MCP 2026-07-28 +
  tool search + PTC、运行时与会话日志、上下文与子 agent、权限 / 沙箱 / 安全边界、
  **源码级对照 Codex `codex-rs` / DeepSeek Harness `dsh` / Claude Code /
  OpenHarness (Python)** — twelve-dimension table + three delivery forms、多 agent
  与 A2A、memory 与 human-in-the-loop、可靠性与轨迹评测). Source facts come
  from shallow clones at `/Users/argan/Code/codex` (2026-09-16) and
  `/Users/argan/Code/deepseek-harness` (2026-09-15); cite crate / package /
  module names, never line numbers; DeepSeek Harness is "developer preview,
  compatibility-breaking changes expected". Both clones ship their own
  AGENTS.md — do not `cd` into them from a blog shell or their rules leak in;
  05 `evals-and-observability` 10-30 … 11-06 (7 body: 评测集、judge 校准
  (2026 studies: kappa deflation 33–41 pp, style bias dominant, mid-tier +
  debias beats frontier 15× cheaper)、指标矩阵、门禁 / 静默升级 / 在线、trace +
  OTel GenAI semconv (all Development, moved to `semantic-conventions-genai`
  2026-06)、录制回放 / 决策点 / 失败分类 / 反馈绑定、运行时与物理世界仿真);
  06 `production-and-operations` 11-07 … 11-14 (7 body: 网关、成本、延迟、安全
  (EchoLeak CVE-2025-32711, Cursor MCPoison / CurXecute / DuneSlide, MCP
  description poisoning 2026-06-30, OWASP LLM Top 10 2025)、治理与合规 (EU AI
  Act: Digital Omnibus Reg. 2026/1744 in force 2026-07-27, GPAI enforceable
  2026-08-02, Annex III → 2027-12-02, Annex I → 2028-08-02; 中国标识办法
  2025-09-01)、发布工程、飞轮与物理世界 OTA);
  07 `product-and-experience` 11-15 … 11-20 (5 body: 场景选择 (jagged frontier
  758-consultant study, Klarna / IBM / Duolingo reversals)、形态与后台 agent、
  信任校准、呈现与非对话形态、指标与回流). The 应用地图 has a per-layer
  「这一层已写成系列…」 pointer under each L1–L7 heading plus the 已有的文章与系列
  table; the 全栈 map's three former 「系列待写」 spots say 七层齐. Body posts
  run 10–16k chars (tables and worked examples, no padding); the user asked for
  everything to be written first and reviewed together afterwards.
- **Every series ends with a 「系列总结与通关自测」 post** (added 2026-09-16
  for all 21 series): `_posts/<last-post-date>-<series-key>-series-recap-and-self-test.md`,
  `date: <same day> 20:00:00` so it sorts after the last body post without
  moving the timeline. Bare timestamps like that are UTC by the YAML spec —
  Jekyll rendered them as 04:00 the *next* day Beijing, after the following
  series' overview (filename date = 00:00 local), so every recap showed up
  inside the next series (2026-09-16). `_plugins/local_dates.rb` now
  reinterprets a zero-offset `date:` / `updated:` as wall-clock time in
  `site.timezone`, so write times without an offset like everything else.
  When the next overview shares the day with the previous series' last post
  (pretraining overview on 04-09), give the overview `date: … 22:00:00`. Title `系列名（NN）：系列总结与通关自测` with NN = body
  posts + 1, tags copied from the overview. Fixed structure: intro with three
  `[^q0–2]` questions → `## 一、总览` (one table 篇 | 问题 | 一句话结论 | 必记
  + 章节安排) → `## 二、逐篇回顾` (per post: 核心问题 / 结论 / 必记 / 常见误解)
  → `## 三、贯穿全系列的几条线` (+ concept table; at most one Mermaid, only for
  real dependencies between quantities) → `## 四、常见误区` table →
  `## 五、通关自测` (A 判断与计算 10 · B 跨篇综合 5 · C 面试题 6–8 with 答案要点 /
  追问方向 / 好答案与一般答案的区别 · D 掌握判据) → `## 六、下一步`
  → footnotes. **「六、下一步」 is one section**: an opening paragraph naming the
  layer the series covers, then one bullet per adjacent topic it deliberately
  leaves out — what the topic is, what this series does with it instead (takes
  it only as input / only the transport layer / reads its structure without
  optimising it), and a link to the series that owns it where there is one
  (topics no series covers stay on the list without a link); the
  「本系列在整张地图上的位置（Lx）」 bullet last, then a closing line
  `回到总纲：[《…》](…)。`. It was two sections until 2026-11-23 — 六、下一步
  (links to other series' overviews and the maps) and 七、延伸阅读 (the
  「本系列的边界」 paragraphs that had moved out of the overview on 2026-09-20)
  — which repeated each other topic by topic; the 28 recaps that had both were
  merged, the 4 that only ever had 六、下一步 were already in this shape.
  **「二、逐篇回顾」 must answer, per post, the questions the
  overview's 分章导读 raises for that post** (reader feedback 2026-09-17/20:
  「总纲每一篇都抛几个问题，系列总结务必回应」) — copy the questions into the
  核心问题 cell and give the checkable answer. No 本文小结, no
  下一篇, no lab. Every number must come from the series' own posts. The old
  「系列总结」 sections in the last body posts were removed (本文小结 kept,
  chapter numbers / 章节安排 rows renumbered); overviews got a 分章导读
  subsection and a 章节目录 row; the maps' 篇数 / 时长 count body posts only and
  say so. Adding a body post to a series later means renumbering the recap's
  NN and adding a row to its tables.
- Cite source as path + function/class name, never line numbers.
- Length is not a target; rigor and organisation are. Structure: (update note) →
  intro with the post's core question → `## 一、总览` (ending with 本文的章节安排)
  → body (`##` Chinese numerals, `###` Arabic) → `## N、本文小结` →
  `## N+1、自测` → `[^qN]:` footnote definitions. **No `## 下一篇` section**
  (removed from 178 posts on 2026-09-28: the series box at the top and
  bottom, the 「本系列」 list and the pager already show the next part; the 38
  posts whose 下一篇 was a real transition paragraph — what the next part
  picks up and why — kept it). Write such a transition only when it says
  something a link cannot.
  - **Every guiding question the post raises is answered in a `q` footnote**
    (`[^q0]`, `[^q1]`, …, numbered in reading order, page label
    「本文引导问题答案」). "Guiding question" = a question the text poses to the
    reader and then goes on to answer: the bold core question in the intro,
    the `> **…？**` lead-in under a chapter heading, a `核心问题：` line in an
    overview's 分章导读 or a roadmap's 逐层说明, a question the 小结 /
    「回答核心问题」 chapter comes back to. Each independent question gets its
    own marker right after its 「？」 (inside the `**…**` when bold); a
    multi-clause question whose parts share one answer may carry one marker,
    but the definition must then answer every clause in order. Not guiding
    questions, no marker: question-shaped headings (the section is the
    answer and a marker would change the heading's id), 自测 / 练习 / 面试题
    (they carry `<details>` answers), a `核心问题` that is immediately followed
    by a labelled `**结论**` / `**答案**` paragraph (series recaps), table
    cells, code / output / Mermaid text, rhetorical asides. The definitions
    go after the last body section (after 「下一篇」 if present; kramdown
    renders them at the very end anyway): a checkable answer of one to
    several sentences — numbers, conditions, a yes/no with the reason —
    never 「见下文」, ending with 「详见[第 N 章](#anchor)」 links to the
    chapters that carry the detail (anchor = the `<h2 id>` kramdown
    generates; check `_site`). A post with a chapter titled 「回答核心问题」
    must match that chapter's numbers. Adding a question earlier in the text
    means renumbering the later `q`s (`tools/qfootnotes.py --fix` does it and
    `--check` verifies: every `[^qN]` has exactly one non-empty definition,
    no unused definition, numbers follow reading order).
    The `q` prefix matters: `js/inline-popups.js` skips `fn:q…` footnotes — no
    hover card, click only jumps to the bottom (Q&A is meant to be read after
    the article; hover cards are for explanatory footnotes) — and
    `.footnotes:has(li[id^="fn:q"])::before` labels the list 「本文引导问题答案」
    instead of 「脚注」 (styles at the end of `less/extras.less`). The former folded 「核心问题的答案」 `<details>` block after
    小结 is gone (2026-09); do not add it to new posts. All body posts of the
    algorithm and Infra series carry the footnotes; since 2026-10-01 the
    overviews and roadmaps do too.
  - 自测: 3–10 questions per body post (author, 2026-11-13: 「改成10道以内」; was 3–5; overview posts have none), each with a
    checkable answer (a number, a shape, a yes/no with one reason) — no open
    questions. Every answer sits in its own
    `<details markdown="1"><summary>答案</summary> … </details>` directly under
    the question (a list item's continuation, indented 3 spaces), so the reader
    can try first. `markdown="1"` is required for KaTeX / lists inside. Styles
    for `details` live at the end of `less/extras.less`.
- **Series overview (总纲) template** (unified over all 27 overviews on
  2026-09-20 after reader feedback on the 工具箱 overview: 「作为一篇总纲太啰嗦」):
  内容简介 → 为什么写这个系列 → 系列的整体主线 → 章节结构与分章导读 (each post
  gets its questions) → 贯穿全系列的实践线 / 源码阅读线 (tables with links)
  → 前置要求与说明 → 最终目标. **Not** in an overview: 「阅读路径建议」,
  「怎么学 / 材料 / 顺序」, a 「下一步做什么」 paragraph at the end of 最终目标
  (the recap's 下一步 owns that), 「本系列的边界」 (moved to the recap's
  下一步), a history paragraph such as 「这一层原来是一篇导读 / 这个系列的
  前身」 (no information for the reader), and a 前置要求 row for something the
  series itself teaches (L1 first post teaches the Python subset → Python is
  not a prerequisite). Version baselines (C++17, PyTorch v2.10.0, vLLM
  v0.15.0 …) are stated once, in the overview.
- **Body-post 「一、总览」**: keep the 本文的章节安排 table, but open the section
  with a short paragraph on *why the post is organised this way* (the
  organising axis, e.g. 「按类型信息的流动：表达 → 分发 → 消费」). Do not
  repeat overview material there — no 「本文的读者与读法」, no 「语言标准与
  版本基线」 (removed from the C++ body posts 2026-09-20).
- **A post must be self-contained; the companion script is for reproducing,
  not for understanding** (reader, 2026-09-17: 「看懂文章不应依赖脚本，只有
  需要重现实验才去实验仓拉脚本」). Never write 「脚本里的 X」, 「见 train.py
  第 N 行」 or point the reader at the lab to learn what a thing is; paste the
  code the prose needs (the 20-line loop, the model definition, the
  `get_batch`) into the post and refer to *those* blocks. The lab path
  appears once, in a 「配套代码」 paragraph after 本文小结 — nowhere earlier.
- **「几点」 are written as points** (reader, 2026-09-17, several posts): when
  the prose announces a count — 三件事, 两个习惯, 五个对象, 多出来的四样 — what
  follows is a numbered list starting at 1 (short items) or numbered
  sub-sections (long items), never one sentence with the items joined by
  commas. Do not introduce an item the count did not announce (the 工具箱
  overview said 四块 and then produced a 「第五块」).
- **Long items are paragraphs, not list items** (author, 2026-11-12, on
  vLLM 03's 「向下 / 向上 / 例外」 list: 「太长的段落不要放有序无序列表了」).
  When the items of an enumeration are several sentences each, write each
  as a bold one-line lead `**1、向下：一句话概括。**` (「1、」, not `1.`, so
  kramdown does not make a list) followed by ordinary paragraphs with the
  detail; short sub-enumerations under it may still be a list. Lists stay
  for short items.
- **Box titles in hand-drawn SVGs** follow the Mermaid rule: the first line
  of a box that names it (a package path, a component) is bold and one size
  up with a few px more space below (vLLM 03 包图: `.pkg` 15px / 700).
- **No invented letter codes for components** (author, 2026-11-12, vLLM 03:
  「不要搞什么 A、B、C 缩写了……直接写完整的进程名称。整篇文章都扫一下」).
  Write the real name every time — API Server / EngineCoreProc / WorkerProc,
  not 进程 A / B / C, 「A 侧」, 「B → C」 — in prose, tables, figures and
  slides. Letters are fine only for interchangeable examples (Request A / B
  / C with different token counts).
- **Table headers carry meaning**: no one-character headers (「错」 →
  「错误类型」, 「概念」 → 「对象」 when the column holds objects).
- **Abbreviations get full name + Chinese on first use**: `peft（Parameter-
  Efficient Fine-Tuning，参数高效微调）`, `trl（Transformer Reinforcement
  Learning）`; a term the passage is not about (Jinja, PPL, ridge point,
  Jacobian, SP) gets an inline tip (see below) at its first appearance.
- **No 「本机」, no invented output**: 「本机没有 libtorch，输出标注为预期」, 「（本机就有）」,
  「本机 macOS ld64 的实际输出」 — the reader is not on the author's machine, so
  name the environment instead (「在 M2 MacBook、clang++ 18 上」). What a post
  shows as a result must be real: either output actually produced (state the
  environment), or data from a paper, official docs or a widely accepted
  benchmark (cite the source and date) — author, 2026-11-13: 「除了本机跑出来的
  真实输出，论文/业界公认的数据也是可以的」. Never a made-up 「预期」 / 「示意」
  transcript presented as if it had been run; a clearly labelled illustrative
  sketch (not dressed as program output) is fine.
- **No revision history in a post** (author, 2026-11-14, Discussion #287:
  「不要提旧文章……我这边没有任何历史包袱……每次都当作最新的写，不需要跟之前的版本
  做对比」). Never write about an earlier state of the blog's own content —
  「旧文章里的 X 已改名」, 「旧资料里常见的参数已不存在」, 「本文原来…」,
  「（旧名 … 已没有）」 — in posts, recaps, footnotes or slides: state the
  pinned version's facts only. Deprecated flags / metric names that do not
  exist in the pinned version are simply not mentioned. Changes *of the
  software itself* (vLLM V0 → V1, an ABI switch removed in PyTorch 2.x) are
  technical content and stay when they explain something.
- **Section names take 「」, not 《》** (author, 2026-11-16, Discussion #333:
  「章节不是文章，不要用书名号」). 《》 is for posts, series and books; a
  chapter / section — linked or not — is written `[「与算法工程师地图的关系」](#…)一节`.
- **Why a series sits where it does is stated directly, not as a change**
  (same day, same discussion — an instance of *No revision history*): never
  「它曾在本图作为选修……到 2026 年这个理由不再成立」 or 「地图最初把它列为…」;
  write the reasons it is in the main line.
- **In-series pointers are titles, not numbers** (author, 2026-11-14,
  Discussions #285 / #287: 「第几篇要展开成具体的文章标题和链接」). Write
  `[《Scheduler》](/scheduler-batch-and-fairness.html)`, never 「第四篇」 /
  「（04）」 / a 「机制见」 column of numbers with a legend under the table;
  `[第一篇：标题](url)` labels in recap tables are fine. The vLLM series was
  swept on 2026-11-14.
- **No AI / lecturer voice** (reader flagged 「AI 味太浓」 on: 「一个现实的标准」,
  「出现时就是越界的信号」, 「……就过关了；遇到……也是回到这二十行想」, 「本篇写出它」,
  「一切机制都建立在一个事实上」, 「读的时候带着 L0 第八篇的置信区间」). Write the
  concrete statement instead: what the thing is, what number, where it is
  used. Cut sentences that only grade the reader or announce what the text
  is about to do. More of the same, flagged on Transformer 01 (author,
  2026-11-30, Discussion #376: 「记住，这些都是AI味浓的表现，以后不要用这种
  表述方式了」): 「一个有用的读法：」, 「有一个有用的直觉：」, 「两个观察：」,
  「一层的参数数一数：」, 「数一数图里有几种……——六种」, 「两个不这样取的
  模型：」, 「先把……祛魅」, 「接下来要说一件容易被忽略……的事」, 「更深一层的
  原因……一句话版本」, and a section heading that hides its subject
  (「它在一层里占了三分之二」 → 「FFN 占一层参数的三分之二」). Write the way a
  person would say it — 「可以这么理解：」, 「算一下 GPT-2 一层的参数量：」,
  「这个取法没有限制，Llama-3-8B 和 Gemma 7B 就不是这么做的：」 — or use
  「**说明**：」 + a list; several observations are always a list. A heading
  names its subject. A chapter too thin to stand alone becomes a subsection
  of its neighbour (same discussion).
- **Code and prose must be linkable**: in a multi-line block that the prose
  discusses piece by piece, mark the lines (`# ①`, `# ②` … or trailing
  comments) and refer to the marks. 「逐行解释」 is a code block followed by a
  numbered list ① ② … — not a table. A block that defines classes/functions
  and is followed by printed output must also show the calling code that
  produced the output.
- **Space-aligned `text` blocks → tables, series-wide**: when a post is
  touched for any reason, scan its remaining ```` ```text ```` blocks; about
  70 Infra posts still have column-aligned ones (2026-09-20). `text` stays
  only for box-drawing figures, cell-exact memory/thread maps, terminal
  output and multi-line calculations.
- Series are independent: no links to posts of other series.
- `{%`/`{{` inside code (PTX asm, printf formats, regexes, **Java / C++ nested
  array initializers like `int[][] DIRS = {{1, 0}, {-1, 0}}`**, Go/Jinja
  templates) must be wrapped in `{% raw %}` … `{% endraw %}` or the Liquid pass
  fails the build. Inside a `<div class="code-tabs" markdown="1">` put the
  `raw` pair around the offending fenced block only (`raw` cannot nest). Since
  one bad post aborts the *whole* build, grep new posts for `{{` before
  building: `rg -n '\{\{|\{%' _posts/<new>.md`.
- **图文并茂，一图胜千言.** Posts must not be walls of text. Whenever a
  concept is about *structure, flow, layout, or state over time* (architecture,
  execution hierarchy, memory layout, timelines, decision trees, algorithm
  state evolution), draw it — a diagram is the primary explanation and the prose
  supports it, not the other way round. Before finishing a post, re-read it
  section by section and ask "would a reader understand this faster from a
  picture?"; if yes, add one. Each diagram must carry an explanation the text
  cannot easily give — no decorative figures.
  - **Mechanisms get a data-structure figure, not only a flowchart** (author,
    2026-11-28, Discussion #372 on PyTorch 07: 「对于底层原理的概念，不能只是画
    流程图（算法），还得画数据结构图（内存），程序 = 算法 + 数据结构」). When a
    section explains how something works underneath (a cache, a graph
    transform, fusion, memory reuse, a runtime hook), draw both: the steps
    (Mermaid flowchart) *and* the objects the steps read and write — which
    objects exist, their fields, who points to whom, what sits in which
    buffer, before / after the step (hand SVG: records with field rows,
    arrays with index cells, graphs with real node names, a cut line, a
    highlighted cell). Use the real class / field / node names of the pinned
    source, and follow the figure with a short 「**说明**：」 list. Examples in
    PyTorch 07: `…-dynamo-outputs.svg` (code object → ExtraState →
    CacheEntry), `…-joint-graph.svg` (nodes, edges, cut), `…-grad-fn-node.svg`
    (where saved tensors live), `…-fusion-buffers.svg` (IR nodes and buffers
    before / after fusion, one element's read / write). Generators:
    `~/Desktop/blog-compare/_tools/svg-gen/` (`_svglib.py` is the shared
    helper).
  - **The test is gain, not coverage.** Before drawing, ask what the diagram
    shows that the surrounding text/list/table does not: a mapping (index ↔
    storage), a concurrency relation (two streams, who waits for whom), a
    branching decision, a state that evolves. If the diagram would just
    restate a list with arrows between the items, don't draw it. Concrete
    things that do *not* deserve a diagram (learned the hard way — the
    series-overview post's Mermaid figures were all removed as 画蛇添足):
    reading-order suggestions, chapter outlines, "capability ladders" of
    questions, series roadmaps, anything whose content is a linear list or is
    already a table. Overview/navigation posts usually need a table at most.
  - When a batch of diagrams is added (e.g. by parallel agents working from a
    checklist), re-read each one afterwards with the same question; a
    checklist item is a hypothesis, not a mandate.
  - The converse also holds: "the prose doesn't cover it" is not a reason to
    drop a valuable diagram. If the concept belongs to the post's topic, add
    the prose *and* the diagram together; only skip when the concept is out
    of scope for that post or the diagram adds nothing.
  - Structure / flow / timelines / decisions → ```` ```mermaid ```` (rendered by
    `_includes/rich-content.html`, Mermaid 11.17.2 (was 10.9.1 until 2026-09-16; all 144 diagram posts re-checked with `tools/check-render.cjs`): `~~~` invisible links to force
    row/column order, `classDef` colours, `<br/>` in quoted labels; horizontal
    layouts shrink to unreadable size at 755 px width, so favour `flowchart TB`
    and split overly tall graphs).
  - Cell-exact layouts (byte/sector maps, bank mappings, reduction trees,
    thread→address tables) → monospace ASCII in a fenced `text` block; exact
    alignment matters more than styling here and Mermaid renders them badly.
  - **A fenced `text` block whose lines are space-aligned columns is a table
    — write a Markdown table.** (Reader feedback 2026-09-15/16: 「行列式格式
    固定的 text block 直接用表格表示更清晰」.) That covers concept ↔ post
    outlines, name / formula / where-used lists, numeric lookups
    (loss ↔ PPL, V ↔ ln V), parameter-count / FLOPs sums, reading paths,
    shape ↔ meaning legends. Keep `text` only for things a table cannot hold:
    box-drawing diagrams, cell-exact memory/thread maps, terminal output,
    multi-line calculations. Numeric columns right-aligned (`---:`); formulas
    in cells as `$$…$$` with `\lVert \rVert` / `\Vert` / `\mid` — a bare `|`
    inside a cell ends the cell. Boxes drawn with `┌─┐│` that are really a
    *figure* (e.g. the matmul row-i × column-j picture) belong in an SVG
    under `img/in-post/`, not ASCII.
  - **A `；`-separated enumeration is a list, not a sentence — in cells and
    in prose** (reader feedback 2026-09-30, Discussions #50 / #132 / #136 /
    #137: 「表格中一大堆文字特别是分号分隔的文字可读性很差……分号分隔就是一个
    信号，可以改成无序或者有序列表」). Three cases:
    - Prose 「X 有三个后果：A；B；C」 → a lead-in line plus an ordered /
      unordered list, one item per `；`.
    - A table cell that enumerates ≥ 3 items (`a；b；c`) → one item per
      line inside the cell with `<br/>`. kramdown cannot parse a `<ul>` in a
      cell (it is escaped to text), so `_plugins/table_lists.rb` turns every
      `<br/>`-separated `<td>` into a real `<ul class="cell-list">` at build
      time — `<br/>` *is* the in-cell list syntax; never write `<ul>` in a
      cell. `<th>` is left alone (a two-line header is a wrapped label).
      Keep the table when the row/column relation carries meaning
      (name ↔ 负责 ↔ 要会的, 篇 ↔ 问题 ↔ 结论).
    - Do **not** turn such a table into a nested list, even when most cells
      are enumerations (章节安排 tables, per-post recap tables). The
      2026-09-30 sweep did that for 140 tables and the reader asked for the
      tables back (Discussion #132: 「不如原来的表格清晰，全部改回来。表格的
      无序列表要不用 `<br>` 要不直接用 `<ul>`」) — the row/column grid is
      the point; `<br/>` inside the cell is the list. The revert kept the
      `<br/>` cells (`~/revert_sweep.py`, 520 tables / 1881 cells).
  - **Parenthetical glosses of a term become inline tips**, not inline
    parentheses: write `[总变差距离](# "tip: total variation distance，…")`
    instead of `总变差距离（total variation distance：…）`. Same for a term
    that is used before its own post explains it (name the post in the tip).
    Keep the parenthesis when it is part of the argument (a number, a formula
    step), not a definition. Tips must not contain `"` or, inside a table
    cell, `|` (use `∣` U+2223 for absolute values).
  - **When to use an inline tip — the one test (author, 2026-09-17): is the
    concept the *subject* of this passage, or a *bystander*?** A tip is for a
    term that merely appears in the context of what is being explained — the
    reader may not know it, but this passage is not about it (总变差距离 while
    explaining KL; 感受野 while listing CNN topics on the map). If the passage
    *is* explaining the concept — its definition, an analogy for it, why it
    works — that goes in body text, never a tip, however short it is: the
    tensor-as-flat-buffer paragraph in L0 一, the dropout / chaos-engineering
    comparison in L3 四 are body text because those sections are about
    tensors and dropout. Corollary: the same term is a tip in one post and
    body text in the post that owns it; and answers to a post's own core
    questions are `[^qN]` footnotes (jump, no popup), not tips.
  - **Key derivations get the loop next to the formula** (2026-09-17, from a
    reader-perspective review): a `∑` is an inner `for`; `2mnk`, `∂L/∂W = XᵀG`
    (why the transpose: `dW[r][j] += X[i][r]*G[i][j]` sums over the shared
    index `i`, i.e. reads a *column* of X), `softmax(QKᵀ)V` are written as
    3–8 lines of plain Python loops in L0 一 / 七, L3 一, 04 一. Do this for
    new derivations whose formula hides an index being summed over. Java
    analogies are used only when they are exact (tensor = flat buffer +
    strides, broadcasting = stride 0, backprop = error attribution down the
    call stack, dropout = chaos engineering); gradient descent ≠ PID / rate
    limiter and weight decay ≠ pool eviction — do not add those.
  - **Hardware honesty paragraph**: each map's 配套代码 section (and the labs
    README) states what runs on a laptop CPU / MPS and what truly needs an
    NVIDIA card (05 CUDA, 06 NCCL) or many cards (07, 09 verl). "千卡 / H100"
    figures in posts are accounting, not requirements — say so where it
    matters instead of a generic "no GPU needed" reassurance.
  - Anything neither handles well (log-axis plots, precise geometry, dense
    grids) → generate an SVG/PNG into `img/in-post/<post-slug>-<name>.{svg,png}`
    and embed with `![alt](/img/in-post/...)`. **A hand-drawn SVG's root must
    carry `width` and `height`, not only `viewBox`**: an `<img>` of such an SVG
    has no intrinsic size and, inside the shrink-wrapped `.fig-media` wrapper,
    lays out at 0 × 0 — the picture silently vanishes, only its caption shows
    (17 figures shipped like that on 2026-09-21; readers reported 「图片没有正确
    显示」). `check-render.cjs` now fails a page on it (`zeroImgs`), and
    `js/figures.js` widens such an image to the wrapper as a fallback.
  - **No `|` in an image's alt text** (`![… |log Z| …](/img/…)`): kramdown
    reads the line as a table row, the image never renders and the Markdown
    source shows up as a table cell (happened twice, 数学 05 and 预训练 05).
    Write 「log Z 的绝对值」 or 竖线 instead. `check-render.cjs` fails a page
    on it (`rawMd`: a `td`/`p`/`li` whose text contains `](/img/in-post/`).
  - **Deck Mermaid: pick the orientation from the natural aspect ratio.** The
    deck caps a diagram at 1203 × 420 (ratio 0.35); a tall `flowchart TB`
    chain (h/w > 1.2) is scaled to a third and unreadable, a 6-node LR chain
    with long labels (h/w < 0.15) becomes a thin strip. `node
    tools/deck-mermaid-sizes.cjs slides/<key>/play` prints each diagram's
    viewBox and h/w: flip TB ↔ LR when it is far from 0.35, then tune
    `wrappingWidth` (narrow → nodes wrap taller, wide → shorter). Never build
    the init line with Python `%d` formatting — it eats the `%%`.
  - **Article Mermaid: an LR chain of more than ~4 labelled nodes renders as
    a strip.** The article column is 835 px wide; the SVG is scaled to fit, so
    a `flowchart LR` whose natural width is 1,600+ px comes out 80–200 px tall
    with ~9 px text (`check-render.cjs` prints `sizes:` — anything under
    ~250 px tall on a diagram with more than a handful of nodes is suspect).
    Default to `flowchart TB` for chains and decision trees; use LR only for
    ≤ 4 nodes or for two-column pairings (`A1 --> B1`, `A2 --> B2`, … with
    no `~~~` chain — in LR the `~~~` chain puts the rows into successive
    ranks, i.e. side by side). Two side-by-side panels = `flowchart TB` with
    `subgraph … direction LR` and `P1 ~~~ P2` between the subgraphs; a
    subgraph's `direction` is ignored as soon as an edge crosses into one of
    its nodes from outside, so connect subgraph-to-subgraph instead. Nodes
    with no edges between them share one rank and line up perpendicular to
    the flow — chain them with `~~~` to stack them. `timeline` clips long
    Chinese labels; use a flowchart with subgraphs per era instead.
    `xychart-beta` works (Mermaid 11.17) but needs an init to be legible:
    `%%{init: {"xyChart": {"width": 760, "height": 340,
    "plotReservedSpacePercent": 60}, "themeVariables": {"xyChart":
    {"plotColorPalette": "#c0392b, #5b8fd6, #4d9a5c"}}}}%%` — the default
    palette is a near-invisible lavender and the default height 500; axis
    labels are not entity-decoded (`&lt;` shows literally), so write 「不到
    1K」 not `<1K`. Chart data that is illustrative, not measured, must say
    so in the caption（示意）.
  - **A PASS with `mermaid=0` on a page that has diagrams is a vacuous pass.**
    The checker disables the cache, so mermaid.min.js (2.4 MB) is refetched
    from jsDelivr every run; on 2026-09-30 the CDN took > 60 s and the old
    20 × 1.5 s loop returned an early snapshot with nothing counted. It now
    waits up to 90 s, requires `document.readyState === 'complete'` on a
    populated body, counts `div.language-mermaid pre code` as pending, and
    **fails on any `pending`** (printed with the readyState) — rerun rather
    than trusting the other numbers on such a page.
  - Verify rendering in a real browser (`jekyll serve` + check `.mermaid-error`
    and eyeball each SVG's size), not just `jekyll build`. Use the checker
    script for this:

    ```bash
    jekyll serve --future &                              # http://localhost:4000
    ~/.claude/skills/browser/scripts/start.cjs           # Chrome with CDP on :9222
    node tools/check-render.cjs <post-slug> [<post-slug> ...]
    ```

    `check-render.cjs` opens each `/<slug>.html` in its own Chrome tab, waits
    for Mermaid to finish, prints `[PASS]`/`[FAIL]` with `mermaid/ok/errs`
    counts, the first lines of any failing diagram source (`errTexts`), each
    SVG's rendered size (`sizes`, flag anything > 1600 px tall or squeezed
    < 450 px wide), `/img/in-post/` image sizes, broken images and `<pre>`
    blocks that overflow horizontally (`widePre`), then closes the tab. Safe
    to run from several agents in parallel. Post slug = file name without the
    date prefix and `.md`. It needs only the `ws` module, which it loads from
    `~/.claude/skills/browser/node_modules` (the browser skill's install); if
    that path moves, edit the `require` at the top of the script. Hand-drawn SVGs still need an eyeball pass for
    label collisions: `curl -s -X PUT "localhost:9222/json/new?http://localhost:4000/img/in-post/<name>.svg"`
    then `~/.claude/skills/browser/scripts/screenshot.cjs` and view the PNG.
  - Mermaid pitfalls seen so far (10.x and 11.x alike): reserved words as node IDs (`end`,
    `call`, `click`, `style`, `class`, `default`, `graph`, `o`, `x`) break parsing —
    also as `classDef` names (`classDef graph …` killed a diagram in 2026-09);
    always quote labels and write literal `[`/`]`/`{`/`}` as `#91;`/`#93;`/
    `#123;`/`#125;`; one message per line in `sequenceDiagram`, no `;` inside.
  - **A flowchart box is title + unordered list, by default** (author,
    2026-11-28, Discussion #372 / PyTorch 07: 「好多的 mermaid 图改成 title +
    无序列表会更好看一些。扫一下，把这个规则记下来」). Whenever a post is
    touched, read *every* Mermaid flowchart in it, not only the one the
    comment points at, and convert the boxes that are one of:
    1. a title followed by two or more plain centred lines → `• ` items;
    2. one body line that is a plain list of separate things joined with
       「 · 」「、」 or 「；」 (`融合 · 内存规划 · 代码生成`) → one `• ` item each;
    3. two or more lines with no title at all → add `<b>标题</b>` (what the
       box is) and list the rest.
    Leave alone: a title with a single short body line (stays centred), a
    single-line box, `{}` decision diamonds, edge labels, and a line that is
    one chain or expression (`mm → add → relu`, `i → max(add(i), 0)`) — a
    chain is one item, never split at the arrows. **Never split a line at**
    (author, 2026-12-01, on the series sweep): a 「：」 or anything after it
    (`行为优化：编译规则、降成本、提一致性` is one line), 「+」
    (`pre-norm + 两次残差相加`), 「/」 (`梯度 hook / reduce-scatter`), or a
    「，」 inside one sentence (`普通优化器，更新 fp32 分片`); and never turn
    part of a line into a lead line of its own under the title
    (`各自轮询：` + list). Once a line is kept for one of these, its 「、」 stay
    too. Content does not change in
    such a pass. Then give the diagram
    `%%{init: {"flowchart": {"wrappingWidth": 440}}}%%` (or whatever keeps
    every item on one line) and look at the rendered figure: an item that
    wraps is shortened or split into two items. Series-deck diagrams are
    exempt: on a 1280×720 slide a list makes the diagram too tall.
  - **Every new multi-line flowchart box gets a title line**:
    `A["<b>标题</b><br/>内容"]` — a short noun phrase (what the box is), the
    detail on the following lines; formulas as `$$…$$`. See *Node titles*
    under `_includes/rich-content.html` for what stays plain.
    Brief used for the diagram pass: `tools/diagram-brief.md`.

## Writing Popup Footnotes & Inline Tips

Supported in all posts within `.post-container` via `js/inline-popups.js`:

1. **External links**: Any `http://` or `https://` link pointing outside the blog
   automatically gets `class="external-link"`, `target="_blank"`, `rel="noopener noreferrer"`,
   a dashed underline, and a top-right `↗` icon (`fa-external-link`).
2. **Standard Markdown Footnotes (Popup Footnotes)**:
   - Write standard Kramdown footnotes: `概念[^name]` and `[^name]: 解释内容（支持完整 Markdown/链接/加粗/代码块）`。
   - Readers hovering or clicking `[1]` will see the explanation pop up right beside the reference without jumping to the bottom.
3. **Inline Tips (原地行内解释)**:
   - For short 1-2 sentence concept explanations where you don't want to navigate to the bottom:
     - Pure Markdown link: `[概念](# "tip: 解释文案，支持 **加粗**、\`代码\`")`
     - Kramdown IAL: `[概念](#){: .tip data-tip="解释文案"}`
     - Liquid Include: `{% include tip.html text="概念" tip="解释文案" url="可选更多链接" %}`
     - Inline HTML: `<span class="inline-tip" data-tip="解释文案">概念</span>`
   - Renders with a dashed underline and top-right `?` icon (`fa-question-circle`), popping up a floating card on hover/click.
