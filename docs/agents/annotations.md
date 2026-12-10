# Comments & highlight comments (划线评论)

Read when: changing `js/annotations.js`, `tools/annotations-worker/`, `less/annotations.less`,
`js/figures.js` / `js/code-copy.js` / `js/table-select.js` / `js/feedback-brief.js` or the
table / code-title plugins; or when answering reader comments and marking them fixed.

## Wording and manuals

- User-facing wording is always 评论 (划线评论 for passage-level ones, 回复 for replies) — never
  标注 / 批注. "annotation" survives only in identifiers, file names and W3C selector terms.
- Two manuals only; keep both up to date when features change:
  - reader-facing `_posts/2026-08-03-a-letter-to-readers.md` (`/a-letter-to-readers.html`): what
    the features are and how to use them, casual tone, FAQ — no implementation detail;
  - maintainer memo `_posts/2026-09-09-blog-memo.md` (`/blog-memo.html`): hosting, config, writing
    conventions, CI, ops, FAQ and a Releases log — bump the log when shipping a feature.

## Answering reader comments / marking them fixed

- Reply in Chinese. The revision workflow (commit to `master`, reply on each comment / Issue,
  改前 | 改后 screenshots) is in `docs/agents/review.md`; the weekly `待修订` issue queue
  (`tools/feedback-queue.cjs`) is in `docs/agents/ci.md`.
- `python3 tools/unreplied-comments.py [N=30]`: top-level Discussion comments with no reply in
  the N most recently updated discussions (JSON; needs `gh` auth).
- A note **with an Issue** is resolved iff that Issue is closed — the only source of truth for
  issue-backed notes. Client caches the state in `localStorage["issueState:<repo>#<n>"]`
  (open 10 min, closed 1 day).
- A note **without an Issue** is resolved by an owner reply matching `RESOLVED_RE`
  (已修正 / 已修复 / 已更正 / 已改正 / 已订正 / 已采纳) or a 🎉 `HOORAY` reaction on the note.
- Resolved notes turn green (`.is-resolved`, ✓) and leave 最受关注的段落.
- A passage with only a reaction (赞) is never considered fixed and has no GitHub object:
  editing its text orphans it and it silently stops rendering.
- Notes whose quote no longer anchors are listed as orphans (「N 条划线评论对应的原文已修改」;
  未定位（原文已改） in the brief).
- The author's own top-level comments are private working notes (AI revision input): hidden from
  readers on the page, but still public in the GitHub Discussion, and read on purpose by the
  dashboard / 修订简报 / `tools/feedback-queue.cjs`. The author's *replies* under readers'
  comments are public.
- 修订简报 lives only in `/admin/stats.html` (`#brief=/slug.html`); `tools/feedback-queue.cjs`
  builds the same brief from `js/feedback-brief.js`.
- Brief scoring: passage = `up × 0.5 + Σ notes(1 + votes)`; `analysis.score` (actionable passages
  + plain comments) is what the weekly queue thresholds on.
- Dashboard 待处理 lists open `待修订` issues first, then `划线评论`, then `dead-links`.

## File ownership

- `js/annotations.js` — comments, 划线评论, passage / section reactions, votes, views, screenshots,
  login. In the bundle (`tools/build-js.sh`) `js/figures.js` and `js/passage-card.js` precede it.
- `tools/annotations-worker/worker.js` — Cloudflare Worker (giscus relay, D1, R2, GitHub App);
  setup in its `README.md`; `wrangler deploy`. URL in `_config.yml` `annotations.api` (empty
  disables the feature); `annotations.issues: true` shows 「同时提交 Issue」.
- `less/annotations.less` — all styles, incl. figures, tables, `.code-block` / `.code-header`.
- `js/figures.js` (captions, code headers, feedback handles), `js/code-copy.js` (copy buttons,
  table copy menu), `js/table-select.js` (cell rectangles), `js/passage-card.js` (share cards),
  `js/figure-export.js` (author-only 下载图片; lazy-loaded, not in the bundle).
- `js/feedback-brief.js` — 修订简报 aggregation, UMD (`window.FeedbackBrief` / `require()`), shared
  with `tools/feedback-queue.cjs`: keep it I/O-free and DOM-agnostic (callers pass
  `dom.parse(html) -> Document`). Its `parseNote` mirrors `parseBodyHeader` in annotations.js.
- `js/vendor/approx-string-match.js` — fuzzy anchoring (MIT, Hypothesis' algorithm).
- `_plugins/table_captions.rb`, `_plugins/table_rowspan.rb` (`:documents, :post_render`, posts
  only), `_plugins/code_titles.rb` (`:documents, :pre_render`), `_plugins/code_lines.rb`.

## Contracts: comment format and anchors

- A 划线评论 is a normal top-level comment of the post's giscus Discussion with this body:

  ```markdown
  > quoted passage
  >
  > <sub>[§ 原文位置](https://arganzheng.life/<slug>.html#annot-<fnv1a of quote>)</sub>

  note (Markdown)
  ```

- Inside the `<sub>` line, optional suffixes: ` · 位于「<section>」` (nearest `h2/h3` above the
  passage), ` · [⚑ Issue #N](url)`, and `-cells-R-C-DR-DC` on the § link (table rectangle).
- A plain (non-passage) comment filed with an issue starts with `<sub>[⚑ Issue #N](url)</sub>`.
- `hash` = `annotHash(exact)` = the `#annot-<hash>` id. The blockquote text is the W3C
  `TextQuoteSelector.exact`; anchored exactly, else fuzzily.
- **Quote escaping**: `escapeMarkdown` must produce `1\.5px`, not `\1.5px` — a backslash before a
  digit is literal in GFM, the parsed quote gains a `\` and its hash no longer matches the link.
- One thread per passage: further notes are top-level comments with the same quote (grouped by
  identical anchor range) or replies (`replyToId`); a selection inside an existing passage opens
  that thread, not a new editor. Re-selecting your own quote means "fix my note" (「编辑评论」),
  not "add a second one".
- Links: `#annot-<hash>` opens a thread; `#hl=<readable text>` (分享 of an uncommented passage)
  flashes it for 2.5 s. Both handled on load *and* on `hashchange` (giscus opens `§ 原文位置` in
  the same tab). Do not emit Text Fragments (`:~:text=`): hidden from `location.hash`, native
  matcher breaks on footnote markers, `::target-text` never clears. Old `:~:text=` links are
  still parsed.
- Marks: `<mark class="annotation-hl">`, one mark per text piece carrying every covering id —
  overlaps never nest; marks wrap text nodes only (so bound events and `data-tip` on
  `.inline-tip` / `sup` survive). Reaction-only passages use mark ids `r:<hash>`.
- Mark style: dashed amber underline, no background; `.has-issue` red = a live note there has
  an *open* Issue; `.is-resolved` green. Teal dashed is reserved for `.inline-tip`.
- Only one thread panel exists (`panelState`), in-flow below the paragraph; no hover popups.
  Posting / replying / saving an edit in the panel closes it; the bottom section's editors stay.
- Anchoring waits for `richcontent:rendered` when the post has Mermaid / KaTeX (6 s fallback) and
  re-anchors on every later event.
- `window.BlogAnnotations` is the public seam (end of `js/annotations.js`); `blog:stats` events
  carry counters to `share.js`.

## Contracts: worker, storage, login

- The browser cannot call `giscus.app/api/*` (CORS) or GitHub GraphQL anonymously, hence the worker.
- Routes named here (full list: `worker.js` router / README):
  - `GET /discussions?term=` — giscus public API relay, 60 s edge cache, `&t=` bypasses; payload
    is anonymous, so the client re-queries with the reader's token for `viewerHasReacted`;
  - `POST /token` (giscus session → GitHub token); `POST /discussions` (create the thread);
  - `POST /issues` — optional; needs `GITHUB_APP_PRIVATE_KEY` (secret, PKCS#1 or PKCS#8 PEM) and
    `GITHUB_APP_ID` (var); without them 501 and the client hides the checkbox. Label `划线评论`.
    The Issue is filed *first*, then the comment is posted with the link. The reader's giscus
    token cannot open issues, so the worker acts as our own GitHub App (Issues: write);
  - `POST /comments/images` — login required; client compresses stills to ≤ 1600 px / 3 MB; stored
    under R2 `comments/YYYY/MM/`. GitHub rewrites image URLs to camo; the sanitizer restores
    the canonical Worker `/media/` URL. Images from an unposted draft stay in R2 as orphans;
  - `GET/POST /views` — needs D1 binding `DB` (`wrangler.toml`), else 501 and no counter. Tables
    `views(path, count)`, `views_daily(path, day, count)` (Beijing day). Client POSTs once per
    browser per post per day (`localStorage["viewed:<path>"]`), else GET; localhost never
    increments;
  - `GET/POST /reactions` — D1 `passage_reactions(path, hash, quote, up, share, section, pinned)`;
    legacy `doubt` / `reasons` / `resolved_*` columns are unused (存疑 and 建议修改 were removed;
    old comments stay readable as ordinary comments). `kind:'share'` = +1, no toggle, also bumps
    the article's `shares`;
  - `POST /reactions/pin` — author-only 划重点;
  - `GET /stats` — list badges; excludes the author's notes (`publicCommentCount`);
  - `GET /feedback?path=`, `GET /reactions/top` — dashboard / brief; pinned passages are omitted.
- Reader's own state: `localStorage["react:<path>:<hash>:<kind>"]`; login session
  `localStorage["giscus-session"]` (JSON string, same as giscus' client.js); editor drafts in
  `sessionStorage` (survive the login round-trip).
- Login = redirect to `giscus.app/api/oauth/authorize?redirect_uri=<page>` → `?giscus=<session>`
  → `POST /token` → browser calls `api.github.com/graphql` directly. giscus' endpoints are not a
  public contract — any failure degrades to a 「复制内容」 button (paste on GitHub).
- Section-level reactions reuse `/reactions`: `quote = '§ ' + title` (`CHAPTER_PREFIX`),
  `section = title`; `§ ` rows are never anchored as passages. Only pages with an empty
  `.sec-react[data-title]` placeholder get buttons (today: the ♡ under 随笔 entries). Article
  headings carry **no** buttons. Keep `.sec-react` in `EXCLUDE_SELECTOR`, wechat-export's
  `REMOVE` and `headingText()`.

## Invariants and pitfalls

- **Author's own top-level comments are hidden from readers** (`authorAssociation === 'OWNER'`
  or login == `site.github_username`), with their replies: no highlight, 💬 mark, count,
  最受关注的段落 or bottom-list entry unless `isOwner()`; worker `/stats` subtracts them the same
  way. Page-level hiding only.
- Plain comments and passage notes share `commentEl` / `renderEditor`, so their reply / edit /
  delete / 「同时提交 Issue」 controls are identical.
- Delete: GitHub does *not* cascade. A top-level comment with replies is soft-deleted
  (`deletedAt`); the passage thread vanishes from the article on reload (confirm text says so),
  the bottom list shows 「此评论已删除」 with its replies.
- Comment votes are plain GitHub reactions `THUMBS_UP` / `THUMBS_DOWN`, no own storage. Do not use
  GitHub's native discussion-comment `upvote` (top-level only, no downvote). Do not re-add the
  giscus iframe for reactions.
- Passage 赞 and article 点赞 are anonymous worker counters, no login.
- A passage without notes is underlined only when `up > 0 || pinned > 0`; a share alone never
  creates an underline.
- Author pins (划重点, shown only when `isOwner()`): exact same mark class, underline and panel as
  a reader underline — no author label or colour; can be liked / commented; not a reader signal
  (omitted from `/reactions/top` and `/feedback`). A pin with no comments or likes shows no
  trailing marker, unless every mark sits inside a link that keeps navigating.
- Local previews POST reactions only when `localStorage.annotationsApi` is set.
- 最受关注的段落: rank `赞 + 2 × net comment votes + comments`; needs 2+ scored passages, max 3.
- Spacing: the theme's `.post-container img { margin: 1.5em auto 1.6em }` hits every `<img>` in
  the in-flow panel — avatar rules must reset `margin: 0`.
- Text index excludes footnote markers (`sup[id^=fnref]`, `a.footnote`, `.reversefootnote`),
  annotation markers / panels and the comment section; footnote *bodies* are indexed.
- Mermaid label text inside `.mermaid svg` is indexed (not SVG `style` / `title` / `desc` or
  figure tools); each label is a quote boundary.
- KaTeX: `.katex-html` is excluded, the TeX source in MathML `<annotation>` is indexed, so a
  formula's `exact` is its TeX and a selection touching a formula takes all of it. The `<mark>`
  sits in hidden MathML: `markHost(mark)` (the `.katex`) carries classes, click and marker.
- Highlight inside `.inline-tip`: hover still shows the tip, click opens the thread
  (`stopPropagation`). Inside `a.external-link` the link navigates (use the marker).
- Google AI 模式 (`search?udm=50&q=`): a URL has no system prompt; instructions ride in `q`.
- Passage 分享 goes through `window.BlogShare.open` (`js/share.js`): `threadLink` when the passage
  has comments, else `shareLink` (`#hl=`).
- Screenshots (`⌥S`, scissors on editor / figure / Mermaid / table / code) use system capture
  (`getDisplayMedia`), not DOM rendering — `captureBlock` too.
  - Geometry is read before the browser prompt and refreshed after the frame is ready: Chrome's
    sharing infobar can shrink the viewport.
  - Login is checked before capture; unsupported browsers hide the entry points.
  - Block scissors anchor the comment to the caption / header while capturing the whole block;
    with no reliable anchor the image goes to the bottom editor with a toast.
  - The overlay's 分享 action does not insert or upload a comment image; shown only when
    `BlogShare` and `BlogPassageCard` exist; cancellation is quiet and counts no share.
- Share card of a picture / Mermaid caption uses `FigureExport.png()` (no capture permission);
  `captureBlock` is the fallback and the path for tables / code.

## Figure, table and code-block decoration

- A block's passage is its caption / title text (stable while the alt / title is). The feedback
  button only *selects* it; the normal selection toolbar then appears.
  - Picture: `alt` (「图 N」 alone is the fallback and renumbers). Mermaid: front matter `title:`
    or a first-line `%% 图：…` comment.
  - Table: titled → the title; untitled → the `<thead>` row; header-less → the whole table.
  - Code: titled → the title; untitled → the first `span.line` (from `code_lines.rb`), never the
    whole `<code>` (any edit would orphan the note).
- `figcaption` and `.table-caption` are in `BLOCK_SELECTOR`; `blockFor` redirects a table cell /
  code line / header to the caption or whole block; `.has-note` + CSS `:has()` outline the block.
- `feedback-brief.js` `articleFromHtml` turns `img[alt]` into text so caption quotes anchor in
  static HTML.
- Tool strip of pictures / diagrams / tables floats on the block's own top-right corner, hidden
  until hover / focus-within (`@media (hover: hover)`), always shown on touch. Code blocks carry
  it in an always-visible header bar.
- `code-copy.js` marks the anchor `data-code-copy` once its button is added — without it the two
  MutationObservers keep adding copy buttons to every diagram.
- Table copy menu is `position: fixed` (an absolute one gets clipped in `.table-responsive`).
- 图 N, 表 N, 代码块 N, 文本块 N are independent sequences. 文本块 = no language or `text` /
  `txt` / `plain` / `plaintext`. Panels of one `.code-tabs` group share a number.
- `table_captions.rb` folds the `Table:` paragraph into a real `<caption>` at build time (feed /
  WeChat export / review pages need no JS); `figures.js` moves it under the table and also
  accepts the raw paragraph on pages the plugin does not process.
- `code_titles.rb`: kramdown's GFM fence takes only a language, so `title="…"` is rewritten to a
  block IAL `{: data-title="…"}` before the fence. Attribute order on the rouge wrapper varies —
  `code_lines.rb`'s `BLOCK` regex allows attributes before `class`.
- `table-select.js`: mouse-only; a drag becomes a cell selection only when it crosses a cell
  boundary. `window.BlogTableSelect.current()/clear()` is the seam read by annotations.js.
  Mousedown on `.annotation-toolbar` or `.pa-share-pop` preserves the rectangle; hiding the
  toolbar clears it.
- Author-only 下载图片 (`.fig-download`): shown only while `blog:viewer` equals
  `.post-actions[data-author]` (CSS also needs `html.author-ok`); client-side deterrence only.
  `figure-export.js`'s `asset_v` rides on `<script data-figure-export-v data-wechat-export-v>` in
  `footer.html`. Mermaid PNG falls back to `WechatExport.mermaidToSvg` when the canvas taints.

## Testing and local dev

- `node --test tools/annotations-selection.test.cjs` — text index / selection; it slices
  `js/annotations.js` by function name (`EXCLUDE_SELECTOR`, `isExcluded` … `markHost`,
  `currentRange` … `updateToolbar`): keep those names and their order.
- `node --test tools/annotations-worker/worker.test.mjs` — worker routes.
- `tools/run-tests.sh tools/table_rowspan.test.rb` (also `code_titles`, `code_lines`) — plugins.
  The node tests are not run by `tools/check.sh`.
- After editing JS / LESS rebuild the bundles: `npm run js`, `npm run css`.
- Local worker: `cd tools/annotations-worker && npx wrangler dev` (no login, talks to the real
  giscus API), then in the console `localStorage.annotationsApi = 'http://localhost:8787'`.
- For anchoring only, a static JSON of shape `{discussion:{comments:[…]}}` served with CORS works.

## Comment shell and module API

- `_includes/comments.html` (used by `post`, `header-post`, `keynote`) is an empty
  `section.comment > .annotation-comments` shell with data attributes; list and editor are
  rendered by `js/annotations.js` (same code as highlight comments).
- Repo / category IDs live in the `giscus:` block of `_config.yml`; the giscus GitHub App is still
  the login broker and thread mapping is giscus-compatible: one discussion per `page.url`, so
  renaming a permalink orphans its comments. No giscus iframe is loaded; do not bring it or
  Disqus back.
- `js/annotations.js` owns comments, 划线评论, likes / votes and page views; it runs
  `takeSessionFromUrl()` and exposes `BlogAnnotations.core` (`api`, `graphql`, `getSession`,
  `login`, `ensureToken`) and `BlogAnnotations.viewer()` even on non-post pages; dispatches
  `blog:viewer` (from `onViewerKnown()` / `logout()`) and `blog:stats` (from `renderLikeBar`).
- `js/figures.js` must precede `annotations.js` in the bundle (the caption is what gets
  underlined). Heading anchors are empty `<a>`s with CSS glyphs so heading `textContent`, which
  highlight comments anchor to, is unchanged.
- Comment votes stay GitHub reactions; the article 点赞 is the anonymous worker `/votes` counter.
