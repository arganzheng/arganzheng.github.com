# AGENTS.md

Jekyll blog (`_posts/`, `slides/`, `moments/`), deployed to GitHub Pages from `master`.
This file is loaded into every session: keep it short. Detailed rules live in `docs/agents/`
and are read on demand (table below).

## 交流语言

用户用中文交流时，一律用中文回复：对话里的回复、总结与报告，以及划线评论 / Discussion / Issue
下的回复都用中文。代码、命令、标识符保留原文。

## Read before you start

Before doing a task in the left column, read the file on the right in full. Several may apply
(revising a series post with a diagram: writing + figures + series).

| Task | Read |
|---|---|
| Write or revise any post | `docs/agents/writing.md` |
| Draw or change a figure (Mermaid, SVG, plot, step-through animation) | `docs/agents/figures.md` |
| Add / move / split / rename / re-date a series post; series overview or recap; cite pinned source | `docs/agents/series.md` |
| Write or update a slide deck | `docs/agents/decks.md` |
| Add or change 随笔 (Moments) | `docs/agents/moments.md` |
| Change layout, `js/*.js`, `less/*.less`, `_includes`, `_layouts`, `_plugins` | `docs/agents/frontend.md` |
| Change comments / 划线评论 / likes / the worker; answer reader comments | `docs/agents/annotations.md` |
| Revise posts after feedback; open a PR for review; `tools/review.py` | `docs/agents/review.md` |
| Change build scripts, `tools/check.sh`, workflows, gems / npm; a check or deploy fails | `docs/agents/ci.md` |

New or changed rules go into the matching `docs/agents/` file, as a terse rule without history
(no dates, no "the reader said"). Add a line here only if every session needs it.

## Commands

```bash
npm run build        # css + js bundles from less/ and js/*.js
npm run doctor       # are the tools there and the right version (new machine: npm run setup, then npm run hooks)
npm run check:fast   # ~15 s, no site build (also the pre-push hook)
npm run check        # minutes: adds the site build and link check; CI runs all of it on every push
npm run serve        # jekyll serve --future on http://localhost:4000
node tools/check-render.cjs <slug>   # headless render check; run for posts with diagrams and for decks
```

## Always

Workflow:

- Content changes (posts, slides, figures) are committed straight to `master` and pushed; a PR
  only when the user asks. Run `npm run check:fast` first; afterwards check the CI run of the push
  (`gh run list --workflow check`), deploy does not wait for it.
- Before a large rewrite, split or removal of a post, save the old one: `tools/versions.py save`
  (`docs/agents/review.md`).
- If the user's checkout is dirty in a file you need, work in a separate worktree and
  fast-forward `master`. Never edit their working tree.
- Never edit `css/argan-blog*.css` or `js/blog.min.js` by hand: edit `less/` and `js/*.js`, then
  `npm run css` / `npm run js` (both outputs are committed; `check.sh` fails if they are stale).
- A style / JS change is verified in `_site/` after a `jekyll build` that printed `done in`, not
  from the source.
- Do not `cd` into another checkout that ships its own AGENTS.md (`../pytorch-*`, `../vllm-*`,
  `../tvm-v0.26.0`, `/opt/homebrew`, …): its rules leak into the session. Use absolute paths.

Writing:

- `{{` / `{%` inside code (fenced or inline) must be wrapped in `{% raw %}` … `{% endraw %}`, or
  the whole build fails.
- Every figure and table has a title: image alt, Mermaid first line `%% 图：…`, `Table: …` /
  `表：…` in a paragraph right after the table. Never hand-write the number.
- Figures are Mermaid or hand-written SVG, not ASCII art.
- A post cites only software versions released before its front-matter date, pinned to an
  explicit tag. Source code: 有助于理解的源码要补上，对文章内容没有帮助、只会增加读者负担的删除。 No invented
  output, no revision history in the prose (「旧文章…」, 「本文原来…」).
- Every revision also checks two things (`writing.md`「Every revision」), and the report says what was
  checked: whether the post should move to the latest version, and whether its selection of
  frameworks is still right and covers the current mainstream ones.
- 改文章不能丢原文有价值的内容：可以移到别的文章或系列，但必须有去处；拿不准的列给用户决定
  (`writing.md`「no valuable content is lost」).
- No AI / lecturer phrasing (list in `writing.md`). Headings name their subject.
- Pointers to other posts are `[《标题》](url)`, never 「第四篇」 or a chapter coordinate.
- User-facing wording is 评论 / 划线评论 / 回复, never 标注 / 批注.
- Editing a passage, caption, table title or code title that readers commented on or liked
  orphans those notes.

Series:

- Membership is `series: <key>` front matter (keys in `_data/series.yml`). Never hand-write a
  series nav, a 「系列目录」, or 篇数 / 时长.
- Post dates encode reading order: keep a series contiguous and never interleave two series.
- Changing a series post (content, numbers, figures, order) updates that series' deck in the
  same change. Adding a body post also renumbers the recap post and adds a row to its tables.
- A slug follows the title and content. Renaming needs no `redirect_from` / `comments_path`
  (single-reader site); rewrite every link to the old URL instead.

Front end:

- Do not change heading `textContent`, the shape of `localStorage["blogRead"]` /
  `blogReadProgress`, or the `blog:reading` / `blog:viewer` / `blog:stats` event payloads: other
  modules and reader comments depend on them.
- No jQuery, Bootstrap JS, AnchorJS, Pagefind or Bootstrap 5.
