# Build, checks, deploy, CI

Read when: changing build scripts, `tools/check.sh`, workflows, gems / npm packages, images in
bulk, or when a check or deploy fails.

## Toolchain

- Jekyll 4.4.1 on Homebrew Ruby 4.0 (`/opt/homebrew/opt/ruby/bin:/opt/homebrew/lib/ruby/gems/4.0.0/bin`,
  set in `~/.zshrc`); CI uses `ruby-version: '4.0'`.
- Jekyll 4.4.1 pins `liquid ~> 4`, `rouge < 5`, `json ~> 2.6`: `bundle outdated` lists those three
  until Jekyll 5. Ignore.
- After changing gems: `bundle lock --add-platform x86_64-linux` (runners need it in `Gemfile.lock`).

## CSS / JS build

- `less/argan-blog.less` is the single entry; `@import` order is the cascade order: `blog` →
  `theme-overrides` → `inline-popups` → `comments` → `extras` → `series` → `annotations` → `share`
  → `dashboard`. `theme-overrides.less` and `dashboard.less` are plain CSS kept in Less files.
- `npm run css` → `css/argan-blog.css` + `.min.css`; `npm run js` → `js/blog.min.js` (+ `.map`)
  from the post-page `js/*.js`; `npm run build` = both. `-- --check` on either verifies the output
  is byte-identical to the sources (this is what `check.sh` runs).
- Touching import order or moving rules between Less files: compare with
  `tools/css-compare.py a.css b.css` (cascade-aware: final value per selector/property plus
  order-sensitive pairs), not a text diff.
- `tools/review/review.{css,js}` (review page chrome) are not part of `less/` or the JS bundle.

## Verifying a style / JS change

- The browser reads `_site/css/*.css`, refreshed only by a successful `jekyll build`. An aborted
  build (typically a `Liquid Exception` in an unrelated draft) leaves the old `_site` silently.
- Before reporting a change done: `jekyll build`, confirm `done in …`, then `grep` the changed
  selector in `_site/css/argan-blog.min.css` (or `curl` it from the local server). `lessc`
  compiling, or the source file, proves nothing.
- A headless checker that reuses a Chrome profile must bypass the service worker (CDP
  `Network.setBypassServiceWorker`): `sw.js` serves `?v=`-fingerprinted CSS cache-first, so a file
  swapped under an unchanged `?v=` keeps rendering the old rules.

## `tools/check.sh` (= `npm run check` = pre-push hook)

Mirrors `.github/workflows/check.yml`, ~20 s. Steps:

- Merge conflict markers (`<<<<<<<`, `|||||||`, `>>>>>>>` at the start of a line) in any tracked
  file: Jekyll builds them without complaint.
- `tools/liquid-scan.py`: unescaped `{{` / `{%` inside fenced or inline code in any post / draft /
  slide.
- `tools/deck-lint.py --notes-only slides/*.md`: every speaker-note `<aside>` closes on its own
  slide.
- `css/` and `js/blog.min.js` up to date with their sources.
- `jekyll build --future --unpublished --strict_front_matter -d _site-check` must print `done in`
  (`_site-check/` is gitignored and separate from the `jekyll serve` `_site/`; unpublished posts are
  built so they cannot hide a Liquid error or dead anchor).
- `tools/run-tests.sh`: every `tools/*.test.rb` (Minitest suites of the `_plugins/` transforms). A
  new plugin test only needs to be dropped into `tools/`; CI runs the same script before the build.
- `tools/fa-subset.py --check`.
- `tools/versions.py check`: a figure used by an old version was edited or deleted without a copy.
  Run `tools/versions.py sync` and commit `img/versions/`.
- lychee offline over `_site-check` (skipped when lychee is missing or `SKIP_LINKS=1`).
- `git diff --check`.

Notes:

- `tools/check-render.cjs` (headless Chrome) is not part of it: run it by hand for posts with
  diagrams. It reads `SITE` / `CDP` from the environment.
- Bypass once: `git push --no-verify`.
- `.githooks/pre-push` prepends Homebrew ruby / gems / bin to `PATH` (GUI Git clients run hooks
  with a bare PATH). Keep that.
- Pushing a change to `check.yml` needs a `gh` token with the `workflow` scope:
  `gh auth refresh -s workflow`.

## Deploy

- `.github/workflows/deploy.yml`: builds with the Gemfile's Jekyll, publishes via
  `actions/deploy-pages` (Pages `build_type: workflow`; `https_enforced` on).
- Triggers: push to `master`, daily 00:05 Beijing, manual. The build has no `--future`, so a
  future-dated post goes live on its date; `timezone: Asia/Shanghai` in `_config.yml` decides
  "future".

## Workflows

- `check.yml` (push / PR touching posts, layouts, includes, data, img, js, css):
  `jekyll build --strict_front_matter`; lychee offline over `_site/**/*.html` (every internal link,
  image and `#fragment` must resolve); `tools/check-render.cjs` for the posts changed in the push
  (the 15 newest when only infrastructure changed; `workflow_dispatch` takes explicit slugs).
- Local link check: `lychee --offline --root-dir $PWD/_site --include-fragments --exclude '/tags/?#'
  '_site/**/*.html'` (`/tags/#x` excluded: lychee cannot check fragments on a directory index).
- Never write a literal `<pre>` in inline script comments: lychee treats an unclosed `<pre>`
  anywhere as "rest of the document is verbatim" and silently checks nothing after it.
- `d1-backup.yml` (Sundays, manual): `wrangler d1 export` of the worker's `blog-views` database
  (views, views_daily, votes, shares, passage_reactions) as a 90-day artifact, the only copy of
  those counters. Secrets `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` (Account · D1 · Edit).
  Restore: `wrangler d1 execute blog-views --remote --file blog-views.sql`.
- `links.yml` (Mondays, manual): external links, never blocking; opens / updates an issue labelled
  `dead-links`. Repo variable `DEAD_LINKS_ISSUE` = issue number to keep updating one issue.
- `feedback-queue.yml` (Mondays 09:00 Beijing, manual with `threshold` / `only` / `dry_run`):
  `tools/feedback-queue.cjs` builds each post's 修订简报 with `js/feedback-brief.js` (Node DOM from
  `linkedom@0.18.13`, installed `--no-save`) from worker `GET /feedback`, GraphQL (Comments
  category; needs `discussions: read`), REST (`划线评论` issues + open `待修订` ones) and the live
  pages. It opens / updates / closes one issue labelled `待修订` per post (body = the brief, marker
  `<!-- feedback-queue: /slug.html -->`; updated only when the brief changed apart from the date;
  closed with a comment once the score drops under the threshold, default 3). `Fixes #N` closes it.
  Local: `DRY_RUN=1 API=http://localhost:8788 GITHUB_TOKEN=$(gh auth token) node
  tools/feedback-queue.cjs` (`ONLY=/slug.html` also prints the brief).

## Images

- `img/in-post/` is WebP. For new large images run `tools/webp-images.py` (`--apply` to write); it
  rewrites references and sniffs the real format.
- Screenshots wider than ~1600 px: `cwebp -resize 1600 0` (the article column is 835 px).
- Site-level `img/*.jpg` stay JPEG (og:image targets).

## Other tools

- `tools/md-paste-extension/`: standalone MV3 extension for pasting blog Markdown into an editor
  that uploads pasted image files. Parser test: `node tools/md-paste-extension/test/split.test.cjs`.
  Playwright harness (textarea / CodeMirror / contenteditable):
  `tools/md-paste-extension/test/harness/run.cjs` (needs Playwright + its Chromium, not in the site
  dependencies).

## Soft audit and other checks

- `tools/audit.py` (= `npm run audit`): soft content report `check.sh` does not block on —
  untagged posts, single-use / case-variant tags, missing subtitle, duplicate titles, stale
  drafts, non-WebP or > 300 KB content images, bare `http://` links, and posts with a substantive
  edit (>= 20 lines in a commit touching < 10 posts) in the last 30 days without a matching
  `updated:`. Read-only; `--limit`, `--days`.
- `tools/fa-subset.py --check` runs in `tools/check.sh` and CI; on failure run the script (needs
  `npm install` and `pip install fonttools brotli`) or add the icon to `ALWAYS`.
- `npm run js -- --check` fails when `js/blog.min.js` is stale.
- An overview that links future-dated posts fails lychee until those dates; build locally with
  `--future` to check.
- Code refs: an unlinked `!ref` is a build warning; a link to a missing ref fails lychee in
  `npm run check`.
- Header-less-table audit: `rg -l --multiline '<table>\s*<tbody>' _site --glob '*.html'`.
 
