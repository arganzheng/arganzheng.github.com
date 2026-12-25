# Frontend: layouts, includes, plugins, JS and LESS

Read when: changing page layout, reading position / progress / settings, series boxes, navigation,
search, themes, the service worker, or anything in `js/*.js`, `less/*.less`, `_includes`,
`_layouts`, `_plugins`.

## Build and verify

- No jQuery / Bootstrap JS. `_includes/footer.html` loads one bundle, `js/blog.min.js`, built by
  `npm run js` (= `tools/build-js.sh`). The source list and order live in that script;
  `figures.js` must precede `annotations.js`. Rebuild after editing any bundled file
  (`npm run js -- --check` fails when the bundle is stale).
- Not in the bundle: `js/search.js` (deferred), `js/wechat-export.js` and the other export scripts
  (lazy, author only), `js/dashboard.js` + `js/feedback-brief.js` (`/admin/`). The mobile navbar
  toggle is inline in `_includes/nav.html`.
- Bootstrap 3 CSS stays (`css/bootstrap.min.css`: grid, navbar, tables, `.embed-responsive`,
  `.visible-*` / `.hidden-*` are in use). Do not swap in Bootstrap 5.
- Local CSS/JS in `head.html` / `footer.html` carry `?v=<asset_v>` (content hash,
  `_plugins/asset_version.rb`). Reference a new local asset the same way.
- Font Awesome is a self-hosted subset written by `tools/fa-subset.py`; ~150 common icons are
  always included (`ALWAYS`). CI runs `--check` and fails with the missing icon names: then run
  the script (needs `pip install fonttools brotli`). Its header documents the markup convention.
- `ruby tools/highlights.test.rb` covers `_plugins/highlights.rb`; `js/writing-schedule.js`
  exports Node-testable helpers.
- Do not bring AnchorJS back: `js/toc.js` owns heading anchors (both running = two `#`s).

## `<head>`, themes, colours

- Load order (`_includes/head.html`): `bootstrap`, `argan-blog`, `github-markdown` are blocking;
  `syntax.css` and the Font Awesome subset load via `media="print" onload="this.media='all'"`
  + `<noscript>` fallback.
- `js/search.js` is `defer`: `_includes/search-overlay.html` must wait for `DOMContentLoaded`
  before touching `BLOG_SEARCH`.
- CDN URLs are explicit `https://`, never protocol-relative.
- Theme is set before CSS in `head.html` as `data-theme="light"|"dark"|"sepia"`; change it through
  `setTheme()`. Overrides: `less/dark.less`, `less/sepia.less`. Sepia is a light theme: never set
  `color-scheme: dark` for it.
- Brand teal is `@brand-primary: #00788f`; the hex is also repeated as a literal in other LESS
  files, `archive.html`, `slides.html`, layouts, `_includes/search-overlay.html`,
  `js/wechat-export.js`: grep `00788f` before changing it.
- Muted text is `#6a6a6a` (`@gray`, `.text-muted`) / `#59636e` (`@annot-faint`). Nothing lighter
  on white; Lighthouse contrast stays at 0 failures.
- `/tags/` lists ~1400 entries: keep its per-entry markup lean and free of HTML comments.
- Sidebar readability overrides live at the end of `less/extras.less`, not in `sidebar.less`
  (also there: `.tag-cloud`, `.post-stale`, `.heading-anchor`). Dashboard: `less/dashboard.less`.

## Reading position and progress

- `js/reading-position.js`: progress bar + continue-reading prompt. Requires `.post-length`; skips
  Moments. Stores `localStorage["readpos:<pathname>"]`; dispatches `blog:reading` on `document`,
  detail `{path, p, active}`.
- `js/read-progress.js` listens for `blog:reading` and stores normalized paths in
  `localStorage["blogReadProgress"]` as `{p, a, t, u?}`: `p` max fraction (2 decimals), `a` active
  ms, `t` update time, `u: 1` = reader manually unmarked the post.
- It tracks only pages with `.post-actions .pa-read` outside `.private-post`. Auto-mark at
  `p >= 0.9` once `a >= max(20000, minutes * 60000 * 0.3)`; `minutes` =
  `.post-length[data-minutes]` (`_includes/post-meta.html`), default 1. Partial markers begin
  at 10%.
- Keep `localStorage["blogRead"]` and `BlogReadProgress.isRead` unchanged: `js/mindmap.js` and
  `js/continue-series.js` read them.
- Series box (`_includes/series-nav.html`): `_plugins/series_pages.rb` sets `series_minutes` from
  tag-stripped content; `.sb-remaining` shows unread count + estimated time from `blogRead`;
  `.sb-complete` announces when every member is read and links to the next learning-map series,
  or `/series.html` when there is none.
- `js/continue-series.js` (home / Series banner) reads the public-only `/series-map.json`
  (`_plugins/series_pages.rb`). `blogContinueDismiss` stores dismissed series;
  `sessionStorage["blogResume"]` makes `reading-position.js` resume that `readpos:` target directly.

## Reading settings and focus mode

- `js/reading-settings.js` + an early script in `_includes/head.html` persist size, width, font,
  focus in `localStorage["reading-settings"]`, applied as `data-rs-*` on `<html>` before styles
  load. Allowed values are validated in the head script: add a new value in both files.
- `html.rs-focus-page` marks post pages; `less/reading-settings.less` scopes focus layout to it.
  Focus column cap: 1800px.
- Entry: navbar `.nav-focus-mode` (post pages); the top-right Aa pill opens the same settings
  panel. The 配色 row goes through `setTheme()`.
- 恢复默认 resets size, width, font, paper, not focus; in dark mode it only clears the remembered
  daytime theme.
- Focus enters fullscreen on `documentElement` when supported; leaving fullscreen exits focus;
  after reload / navigation restores focus, the first plain click or scroll key re-enters it.
- Escape and the focus keys (`j`/`k`, `d`/`u`, `gg`/`G`, `h`/`l`, `?`) must stay inert in
  editable fields, while the settings panel or another overlay is open, with modifiers, and
  during composed input.

## Post page chrome

- Layouts `post`, `header-post`, `keynote` share `_includes/post-meta.html`, `post-stale.html`
  (first thing in the post column), `post-actions.html`, `post-license.html`, `backlinks.html`,
  `related-posts.html`, `comments.html`. Change all three together.
- All three pipe `content` through
  `replace: '<img src=', '<img loading="lazy" decoding="async" src='`: content images are lazy.
- `js/toc.js` builds the catalog at every width and appends an empty `a.heading-anchor` to every
  heading in `.post-container`. Keep the glyph in CSS so the heading's `textContent` (what
  highlight comments anchor to) is unchanged. Copy uses `window.BlogCopy` (`js/code-copy.js`).
- OUTLINE under 1200px: `.outline-reopen` opens the catalog as a drawer (`body.outline-open`,
  `.outline-backdrop` created by `toc.js`, styles at the end of `less/theme-overrides.less`);
  ≥ 1200px stays a sticky column. It is CSS plus a `matchMedia` branch in `initCollapse`.
- `js/section-fold.js`: h2/h3 fold controls; TOC and anchor navigation must reveal folded targets.
- `js/anim.js` (not in the bundle; `js/figures.js` loads it when the page has an
  `img[data-steps]`, hash from `data-anim-v` in `footer.html`): step-through animations. It adds
  `.sa-bar` under the figure's `.fig-media` and, on first use, an `<object class="sa-stage">` of
  the same SVG that hides the `<img>` (`.fig-media.sa-live`); the SVG is scripted through
  `contentDocument`, never inlined (its styles, ids and embedded fonts would leak into the page).
  `.sa-bar` / `.sa-stage` are excluded from annotations and stripped by the exports, which keep
  the `<img>`. Styles: `less/anim.less`. Authoring: `docs/agents/figures.md`.
- `js/diagram-zoom.js`: lightbox for Mermaid diagrams and content images (>= 200 px natural width,
  not inside `<a>`), `window.DiagramZoom.open(el)`. Open it only from the 放大 button
  `js/figures.js` puts in `.fig-tools`: never by clicking the picture (a caption-selecting drag
  opened it over the 划线 toolbar), no `zoom-in` cursor.
- Plugins: `_plugins/related_posts.rb` → `post.data['related']`; `_plugins/backlinks.rb` →
  `post.data['backlinks']` (uses `_plugins/wikilinks.rb`); `_plugins/highlights.rb` runs after
  wikilinks. All must preserve code / math spans and handle public and private posts.
- `post-license.html`: in `_config.yml` `license.note`, `%url%` = the article link (Liquid cannot
  take `{url}` inside `{{ }}`).
- Stripped from the WeChat export: `.post-stale`, heading anchors, the license notice.

## Action bar, stats strip, author gate

- `_includes/post-actions.html` + `js/share.js` + `less/share.less`: bordered card right under the
  article body (first thing after `<!-- /article -->`, before series TOC / license / pager).
- 点赞 is anonymous: worker `GET/POST /votes`, body `{path, dir, prev}`, choice in
  `localStorage["vote:<path>"]`. Every completed share is one `POST /shares {path}`.
  localhost never posts.
- `.post-stats[data-path]` is one text strip (阅读 · 点赞 · 评论 · 分享) painted by `paintStrip`.
  Post page: 点赞 + 分享 from `GET /votes`; views / comments arrive from `annotations.js` as
  `blog:stats` (`{views}` / `{comments}`). List pages (`index.html`, `life.html`) have no buttons,
  only strips, filled by one `GET /stats?paths=…`.
- `annotations.js` dispatches `blog:viewer` (detail = viewer, null on logout) and exposes
  `BlogAnnotations.viewer()` and `BlogAnnotations.core` (`api`, `graphql`, `getSession`, `login`,
  `ensureToken`), also on non-post pages.
- Author-only UI shows when the `blog:viewer` login equals `site.github_username`. `author-ok` on
  `<html>` is resolved site-wide and restored from `localStorage.blogAuthor`; it gates
  `.nav-private` and the dashboard's `#dash-schedule` / writing group.
- Share menu: one body-level `.pa-share-pop`; author-only `.pa-download` 导出 menu:
  `.pa-share-pop.pa-export-pop`; opening one closes the other. No third-party script
  (`js/vendor/qrcode.min.js` is lazy). 「生成图片」 is for passage and Moments shares only.
- Gotcha: `.pa-sp-item { display: flex }` overrides the global `[hidden]`; keep
  `&[hidden] { display: none; }` nested in its `less/share.less` rule.
- Exports resolve relative URLs against the canonical page URL, not localhost. PDF export sets
  the light theme + `html.print-export` and restores on `afterprint`. Whether the WeChat editor
  accepts base64 images on paste is only verified by pasting.

## Private posts (`visibility: private`)

- `_plugins/private_posts.rb` (high-priority hook) removes them from `site.posts` before browse /
  search consumers, sets `sitemap: false` + `noindex: true`, and keeps them renderable at their
  original URL in a separate collection.
- The `<html>` gate is set before styles load; `share.js` reveals the page only after
  `blog:viewer` confirms the author. Jekyll still writes the HTML: source and deployed markup
  remain public, so this is not secrecy.

## Old versions (`_versions/`, `/versions/`)

- `_plugins/versions.rb` + `tools/versions.py` (both headers document the format). Snapshots are the
  collection `versions`, not in `site.posts`: absent from home, series, tags, search, feed, sitemap;
  `noindex`. A `_plugins/` text transform must accept the collection labels `posts` and `versions`.
- `/versions/<slug>/<date>.html` (layout `version`) is readable by anyone with the link, so posts can
  cite it. The entry points are author-only: 历史版本 in `post-meta.html` (`.post-history`),
  `/versions/` and the compare pages (`visibility: private`).
- Compare page: `_layouts/version-compare.html`, `js/version-compare.js` (not in the bundle),
  `less/versions.less`. Each side is the real page in an iframe with `?pane=1`; `head.html` then sets
  `html.pane`, which hides the page chrome and turns off view counting and reading progress. New
  page chrome must be hidden there too.
- `Versions.compare` statuses: `missing`, `similar` (idf cosine over the new posts, their series and the posts they link to),
  `moved` (same title or file in another post), `kept`.

## Home, lists, archive

- `_plugins/home_flow.rb` sets `hidden: true` on `category: life` and `pinned: true` posts so
  jekyll-paginate drops them from the home flow without gaps; `site.posts`, archive, tags and feed
  still include them.
- `_plugins/slides_date.rb` gives decks a date from a `YYYY-MM-DD-` filename prefix, drops a
  future-dated deck from a build without `--future`, and removes that series' `slides:` link from
  `site.data.series` for that build. Deck dating rules: `docs/agents/decks.md`.

## Search and link previews

- `_plugins/search_index.rb` emits `/search/meta.json`, `/search/idx/<0..255>.json`,
  `/search/doc/<slug>.txt` and `/search/preview.json`; consumers are `js/search.js`
  (+ `_includes/search-overlay.html`) and `js/link-preview.js` (shares `InlinePopover`).
- `bucketOf` (JS) and `SearchIndex.bucket_of` (Ruby) must stay in sync, as must the key scheme
  (ASCII words `[a-z0-9_]+`, `~part` for `_`-separated parts, every CJK char and bigram).
- Image results link to `#img=<basename>`, handled by `js/figures.js`.
- Do not replace it with Pagefind: word segmentation is wrong for CJK substring search.

## Mermaid / KaTeX loader (`_includes/rich-content.html`)

- Shared by `head.html` and the slides layouts. Both renderers are lazy and look only inside
  `.post-container`, `.reveal .slides`, `.side-catalog`, `.deck-thumbs`.
- Versions are pinned in the file (Mermaid 11.17.2, KaTeX 0.18.7); our code may reference only
  the public `.katex` / `.katex-display` classes.
- Flowcharts: never hand `$$` to Mermaid (its bundled KaTeX 0.16 mismatches the 0.18 stylesheet;
  its math path collapses `<br/>` and spaces) and do not pre-render KaTeX HTML into labels
  (DOMPurify drops KaTeX's inline `<svg>`). Keep the placeholder flow: `mathPlaceholders()`
  measures after `document.fonts.ready`, as `inline-block`, + 2px each side; `fillMath()` renders
  into `span.mm-math`.
- sequenceDiagram messages are SVG text, so their `$$…$$` is left to Mermaid (`isFlowchart()`,
  `keepMathSpaces()`); `less/theme-overrides.less` resets those messages to font-weight 400.
- `nodeTitles()` (`TITLE_RE`) → `span.mmd-title`; lists → `span.mmd-list` / `.mmd-li` /
  `.mmd-note`. Formulas are measured at their container's size (title 1.1em, note 0.9em); KaTeX in
  diagrams is 1.05em (`.mermaid .katex`, `.mm-probe .katex`). Authoring: `docs/agents/figures.md`.
- Subgraph titles: `liftClusterLabels()` draws each title above the edges on a backing of the
  subgraph fill; `clearClusterTitles()` then moves an edge label that touches a title to just
  above the subgraph's top border, else slides the title to the left / right end of its row,
  else draws the label over the title. Geometry is read from SVG attributes (`translate()`), so
  diagrams that are not displayed yet are handled too. Verify a change to it with
  `tools/mermaid-title-overlap.cjs` over the posts that have subgraphs (`grep -l '^\s*subgraph'`),
  before and after: the total must not rise.
- Loader class names must not collide with other site CSS (`.mm-title` is the mindmap's, hence
  `mmd-`).
- Exports (`WechatExport.mermaidToPng` / `mermaidToSvg`) re-render with `htmlLabels: false`
  (foreignObject taints the canvas), run `texToText()` first and drop `<b>` and other inline
  tags; the HTML export clones the live SVG.

## Service worker and offline

- Root `sw.js`: network-first for HTML and other same-origin assets; cache-first only for
  fingerprinted CSS/JS and versioned KaTeX / Mermaid CDN files. Pages with a robots `noindex` meta
  are not cached.
- Cross-origin CDN requests in CORS mode must ignore cached opaque responses and fetch a readable
  response instead.
- Kill switch: `service-worker: false` in `_config.yml`, then open a page: it unregisters only the
  root scope, clears `blog-*` plus legacy caches, and refreshes once if the page was controlled by
  the root worker. `/moments/sw.js` and `moments-post-*` are left alone.
- Explicit article copies live in `blog-saved-v1`, managed by `js/offline-save.js` and listed in
  the saved-cache manifest.

## Author dashboard (`/admin/stats.html`)

- `admin/stats.html` (`_layouts/dashboard.html`, `sitemap: false`, `noindex: true`) +
  `js/dashboard.js`. Build-time data: `window.DASH_META` (per-post
  `[date, updated, source path, category]`), `DASH_SERIES`, `DASH_SCHEDULE`.
- `_plugins/writing_schedule.rb` parses raw `_posts` with safe YAML because future posts are
  absent from `site.posts`; it excludes private / unpublished entries.
- GraphQL: alias a second `comments(...)` field. Two response keys named `comments` is a
  validation error that looks like a login failure.
- 待修订 list: worker `GET /feedback` with no path returns every post in one call; a post is
  listed only when it has an open `划线评论` / `待修订` issue.
- The series funnel's cumulative counts include readers who land mid-series.

## Series boxes, roadmap, `/series.html`

- Series boxes: `series-nav.html` (top, `.series-box`, keeps class `.series-nav` that the
  WeChat export / annotations exclude; overrides the generic `.post-container details` box
  from `extras.less`), `series-side.html` (「本系列」 under OUTLINE in the sticky catalog column
  of the three post layouts; the outline's `max-height` shrinks when present),
  `series-toc.html` (bottom, list unfolded, keeps the 上一篇 / 下一篇 line so the two boxes look
  alike), `post-pager.html` (series-aware; chronological for non-series posts).
- `/series.html`: `_plugins/series_pages.rb`, layout `series-index`, one
  `_includes/series-tree-item.html` per series, styles `.series-tree` in `less/series.less`,
  nav entry **Series**. Maps open, series closed; `/series.html#<key>` opens that series via a
  small inline script and `:target` highlights it. Keep it a plain tree.
- Overview posts: `_includes/roadmap-box.html` renders `.series-box.roadmap-box` at the top,
  the same box unfolded at the bottom (`series-toc.html`, carries `.series-toc`) and
  `.side-series.side-roadmap` under OUTLINE (`series-side.html`). Both read `overview_meta`,
  set by `series-context.html`. Unpublished series render through `roadmap-series-link.html`
  as grey 即将发布 text.
- `comments_path`: `comments.html`, `post-meta.html`, `post-actions.html`, the list strips and
  `admin/stats.html` read `page.comments_path | default: page.url`; `dashboard.js` /
  `feedback-queue.cjs` fetch the live page through the redirect stub.
- `js/code-tabs.js` is loaded after `code-copy.js`; choice key `localStorage["code-tab-lang"]`;
  no-JS stacks panels with a language label (`less/extras.less` `.code-tabs`);
  `wechat-export.js` flattens groups into labelled blocks.
- Line numbers / code refs: `_plugins/code_lines.rb` (`:documents, :post_render`) wraps each
  line in `span.line`, sets `data-lines`, adds `pre.lineno` (+ `lineno-3` / `lineno-4` gutter
  widths); counters in `less/theme-overrides.less` (`.line::before`, sticky). Not Rouge's
  `line_numbers`. `js/code-refs.js`: hover a prose ref → lines `.is-active`; click → scroll +
  flash + `pushState`; gutter hover / tap is an x-coordinate test against the `::before` width
  (a pseudo-element takes no events) and opens the ref's paragraph in the shared
  `InlinePopover`.
- `_plugins/local_dates.rb`: a zero-offset `date:` / `updated:` is read as wall-clock time in
  `site.timezone`.

## Popups, footnote list, table cell lists

- `js/inline-popups.js`: external `http(s)://` links get `class="external-link"`,
  `target="_blank"`, `rel="noopener noreferrer"`, dashed underline, `↗` icon
  (`fa-external-link`); `fn:q…` footnotes get no hover card (click jumps to the bottom); inline
  tips render with a dashed underline and a `?` icon (`fa-question-circle`).
- `less/extras.less` (end of file): `.footnotes:has(li[id^="fn:q"])::before` labels the list
  「本文引导问题答案」; `details` styles for 自测 answers.
- `_plugins/table_lists.rb`: turns every `<br/>`-separated `<td>` into
  `<ul class="cell-list">` at build time; `<th>` untouched.
- `js/figures.js`: widens a zero-size `/img/in-post/` SVG image to its `.fig-media` wrapper as a
  fallback.
