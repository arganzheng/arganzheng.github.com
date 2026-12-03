# 随笔 / Moments (`/moments/`)

Read when: adding or editing a 随笔 entry, or touching the Moments plugin, layout, JS, styles,
feed, post page (`/moments/post.html`) or the daily review.

## Entry format

- **One file per month**, `moments/YYYY-MM.md`. Layout `moments` comes from the `_config.yml`
  defaults; no front matter needed. Entries sit under dated headings, any order; rendered
  newest first.
- Heading = date · optional `HH:MM` · optional `@place`; body = plain Markdown:

  ```markdown
  ## 2026-09-21 08:02 @深圳湾
  早起跑了五公里。#跑步 #读书/开源

  ![](/img/moments/2026/09/a.webp)
  ![](/img/moments/2026/09/b.webp)

  > 人生到处知何似，应似飞鸿踏雪泥。
  > —— 苏轼《和子由渑池怀旧》

  https://music.163.com/#/song?id=347230
  ```

- `#标签` anywhere in the text (flomo syntax; `父/子` = a sub-tag) → chip + tag page
  `/moments/tag/<标签>.html`; `读书/开源` lands at `tag/读书/开源.html` and counts for `读书`
  too. Not tags: `C#`, `&#39;`, `#1`, URL `#/song`.
- Image-only lines in a row = one gallery (1 large · 2 / 4 two columns · 3+ a 3-col grid).
- Blockquote = quote card, line breaks kept; a last line starting `——` / `—` / `--` is the
  attribution.
- A line that is only a URL of 网易云 / QQ 音乐 / Spotify / Apple Music, or an
  `.mp3` / `.m4a` / `.ogg` link = a player card.
- `[[id]]` links to another entry (not inside code). Entry id = `YYYYMMDD[-HHMM]`, `-2` … on
  collision.
- Images: `img/moments/YYYY/MM/*.webp`, ≤ 1600 px.
- Do not use `<footer>` inside an entry — `blog.less` styles the tag for the site footer.

## Adding an entry

- `tools/moment.py "文字" [--at 地点] [--img a.jpg …] [--quote "…" --by "…"] [--music URL]
  [--tag 读书 跑步/马拉松] [--time "YYYY-MM-DD HH:MM"]` appends an entry: tags go after the
  text as `#读书 #跑步/马拉松`; images → `img/moments/YYYY/MM/*.webp` via `cwebp`, ≤ 1600 px.
- With no arguments it opens the month file in `$EDITOR` under a fresh heading.
- Pins: `_data/moments.yml` (`pinned: []`) is the source of truth; only `/moments/` renders a
  pinned block.

## Pages, feed and search

- `/moments/YYYY-MM.html` — month page; the plugin sets the permalink (pages do not get
  `.html` from the site's `/:title.html` style, and the worker's `VIEW_PATH` wants it).
  Discussion, views and reactions are keyed on this URL.
- `/moments/` — copy of the newest month (`is_index`, `canonical` → month URL,
  `sitemap: false`); `comments.html` / `.post-stats` use `page.comments_path` (= the month
  URL) so the copy shares the month's Discussion, views and reactions.
- `/moments/<id>.html` — shareable entry page (backlinks, shared-tag recommendations,
  `og:image` from the first original picture; month comments, none embedded). A card's date
  link and share link point here; the month stream and heatmap point to the month anchor
  (month URL + `#id`).
- `/moments/tag/<标签>.html` — per tag (`is_tag`, `sitemap: false`): **no comments
  section**, no ♡, no 编辑 / 删除; its 评论 link goes to the month page's `#comments`.
- `/moments/index.json` — `[{id, url, date, month, time, place, tags, text, img, quote,
  refs}]` with entry-page URLs, for `js/moments.js` (随机漫步; 每日回顾 = same day in earlier years,
  else same day-of-month in earlier months, else hidden), `js/moments-filter.js` and the
  daily review.
- `moments.xml` — one `<item>` per entry, 30 newest; `<link>` = entry page, `<guid>` = month
  URL + `#id`; tags as extra `<category>`. `archive.html` shows `[Moments]` rows.
- Search: one document per month page (`search_index.rb` skips `is_index` / `is_tag` pages);
  doc file `<month>.txt` because `js/search.js` derives it from the URL's last segment.
  `#标签` text is part of the body, so it is searchable as is.

## Reader-facing behaviour

- Filter bar (month pages, `/moments/`, tag pages; `js/moments-filter.js`): terms match text,
  tags or place across all entries; 有图 / 有引用 / 有批注 and the inclusive month range
  combine with AND; state lives in the query string.
- Heatmap toggles 17 / 53 weeks, saved as `localStorage["moments-heat"]`.
- Tag chips and the sidebar tree sort siblings by most recent use, then count.
- Thumbnails: 640 px WebP per local image cached under `.jekyll-cache/moment-thumbs/`
  (needs `cwebp`; without it original URLs are used); gallery links keep the originals.
- Card foot: ♡, 评论, 分享 (`.moment-share` → `window.BlogShare.open` of `js/share.js`, plus a
  generated PNG card with a QR code to the entry page; a completed share counts on the month
  path via `POST /shares`).
- Owner controls `.moment-own` (编辑, 批注 → a new `[[id]]` reference, 删除 → `DELETE /moments`
  after a confirm, pin / unpin → `POST /moments/pin`) show only when `js/annotations.js`
  reports the signed-in viewer (`blog:viewer`) = `site.github_username` — so on month pages,
  where the comments sign the author in. Tag pages can rename or merge tags via
  `POST /moments/tags`.

## Daily review

- `.github/workflows/moments-review.yml` sends the Shanghai-date review at 08:00 using
  `SERVERCHAN_SENDKEY` and/or `PUSHPLUS_TOKEN`; manual runs support `dry_run`.
- Preview locally: `node tools/moments-review.cjs --dry-run`; set `REVIEW_DATE=YYYY-MM-DD` for
  a fixed date.

## Post page (`/moments/post.html`)

- `moments/post.html` (layout `bare` = the site `<head>` and nothing else; `noindex`,
  `sitemap: false`), `js/moment-post.js` (**not** in `blog.min.js`), `less/moment-post.less`
  (`.mp-*`). `pwa:` front matter → `head.html` emits the manifest `moments/post.webmanifest`
  and apple-touch-icon `img/moments/post-icon-{180,512}.png`.
- Sign-in = the comments' giscus OAuth (`localStorage["giscus-session"]` → worker `/token`).
- It POSTs to the worker's `/moments`, which — only for the repo owner — commits the entry +
  pictures to `master` as the GitHub App (Contents: write), **in the `moment.py` format**; the
  deploy workflow publishes it.
- Optional Worker secret `MOMENT_KEY` enables API-key JSON or `text/plain` posting on
  `POST /moments` only; author tools remain GitHub-login-only.
- Only this page registers `/moments/sw.js` (offline app shell, staged Android shares, draft
  and retry queue).
- Edit mode: `post.html?edit=YYYY-MM/<id>` → worker `GET /moments`, `PUT /moments
  { month, id, … }` (kept pictures sent as `{ url }`), `DELETE /moments`; `raw` = non-canonical
  body, edited as Markdown.
- Video (`js/moment-video.js`, vendored Mediabunny 1.58.1, MPL-2.0): converted before upload
  to H.264, short side ≤ 720, ~1.2 Mbps; original used when conversion is unavailable, fails
  or does not shrink it. Uploaded file ≤ 50 MB; source limit 500 MB with `MomentVideo` +
  `VideoEncoder`, else 50 MB.
- Worker API and the one-off App permission setup: `tools/annotations-worker/README.md`.

## Changing the plugin, layout or styles

- `_plugins/moments.rb` splits `page.content` on the `## YYYY-MM-DD…` headings and renders
  each entry with kramdown (**no Liquid**); `#标签` are linked before kramdown. Data shapes
  (`page.moments`, `site.data.moments`) are documented at the top of the plugin.
- `_layouts/moments.html` iterates `page.moments` — never `{{ content }}`.
- `.moments-grid` = `aside.moments-side` (`.ms-*`) + `.post-container.moments` (the stream) +
  `.post-container.moments-comments`. The comments block needs `.post-container` for
  `annotations.less`; `js/annotations.js` takes the *first* `.post-container` — the stream —
  as its container.
- Reader interaction reuses the post machinery unchanged: 划线评论 work in the stream;
  `sectionForOffsets` returns the enclosing `.moment[data-title]` as the section; the
  per-entry ♡ is a section reaction (`renderChapterBars` fills any empty
  `.sec-react[data-title]` placeholder; `data-kinds="up"`, `data-icon` / `data-icon-on`),
  stored with quote `§ 2026-09-21 08:02` in `passage_reactions`.
- `EXCLUDE_SELECTOR` has `.moment-head, .moment-foot, .moment-music`.
- `figures.js` skips captions in `.moments` and opens `DiagramZoom` on a `.moment-pic` click.
- `less/moments.less`: put card rules under `.post-container.moments` to outrank
  `css/github-markdown.css` (loaded after our bundle).
- New icons (`fa-shuffle` …) need `python3 tools/fa-subset.py`.
