# Build, checks, deploy, CI

Read when: changing build scripts, `tools/check.sh`, workflows, gems / npm packages, images in
bulk, or when a check or deploy fails.

## Toolchain

- Jekyll 4.4.1 on Ruby 4.0. The versions in `.github/workflows/check.yml` are the reference;
  `tools/env.sh` reads them from there.
- Where the tools live differs per machine: `~/.config/argan-blog/env` (`BLOG_PATH`, `PYFTSUBSET`;
  documented in `tools/env.example`), shared by all worktrees. New machine: `npm install`,
  `npm run setup` (detects and writes it), `npm run doctor` (verifies), `npm run hooks`.
- `npm run hooks` sets `core.hooksPath` to the main checkout's `.githooks` as an absolute path, for all
  worktrees. Do not make it relative: each worktree would then run the hook of its own branch, and
  hooks older than #450 leak `GIT_DIR` into the tests, which write commits and `core.bare` into the
  shared repository.
- The hook runs the `tools/check.sh` of the branch being pushed. A push that takes minutes means the
  branch predates the two tiers: commit, `git merge origin/master`, push again.
- No machine-specific path (`/opt/homebrew`, `/Users/…`, `~/.local/…`) in any other script, hook or
  npm script: a bash script sources `tools/env.sh`, anything else runs as `tools/env.sh <cmd>`.
  Scripts that need `ws` use `require('./ws.cjs')`.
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

## `tools/check.sh`: two tiers

- `tools/check.sh --fast` (= `npm run check:fast` = pre-push hook): no site build, ~15 s on the Intel
  Mac. The list is at the top of the script. A lint belongs here when it takes a few seconds and needs
  no `_site`; add it with a `lint "<title>" "<fix>" <command>` line. They run in parallel, so none may
  depend on another or on wall-clock time.
- `tools/check.sh` (= `npm run check`): the fast tier, then `jekyll build --future --unpublished
  --strict_front_matter -d _site-check`, the search index and lychee (~4 min on the Intel Mac, which
  has no YJIT). Run it when changing plugins, layouts, gems or `_config.yml`; for content the CI run
  is enough.
- CI (`check.yml`) runs both tiers plus the headless render check on every push, but **deploy does not
  wait for it**: after pushing to `master`, look at the run (`gh run watch`) and fix a failure at once.
- `tools/post-lint.rb` stands in for the build in the fast tier: front matter, Liquid syntax, includes,
  links to missing pages / images. It does not see `#fragment`s.
- A new plugin test only needs to be dropped into `tools/` as `*.test.rb`.
- `tools/versions.py check` fails: a figure used by an old version was edited or deleted without a
  copy. Run `tools/versions.py sync` and commit `img/versions/`.
- `_site-check/` is gitignored and separate from the `jekyll serve` `_site/`.
- lychee is skipped when missing or `SKIP_LINKS=1`; the last line then says so.

Notes:

- `tools/check-render.cjs` (headless Chrome) is not part of it: run it by hand for posts with
  diagrams. It reads `SITE` / `CDP` from the environment.
- Bypass once: `git push --no-verify`.
- Git exports `GIT_DIR` to hooks. The hook unsets it, and a test that runs `git` in a temp directory
  must clear it too (`GIT_CLEAN` in `tools/versions.test.rb`), or it commits into the real repository.
- It starts with `tools/env.sh --check` and stops there when a tool is missing or has the wrong
  version. GUI Git clients run hooks with a bare PATH, so the paths must come from the config, not
  from `~/.zshrc`.
- Pushing a change to `check.yml` needs a `gh` token with the `workflow` scope:
  `gh auth refresh -s workflow`.

## Deploy

- `.github/workflows/deploy.yml`: builds with the Gemfile's Jekyll, publishes via
  `actions/deploy-pages` (Pages `build_type: workflow`; `https_enforced` on).
- Triggers: push to `master`, daily 00:05 Beijing, manual. The build has no `--future`, so a
  future-dated post goes live on its date; `timezone: Asia/Shanghai` in `_config.yml` decides
  "future".

## Workflows

- `check.yml` (push / PR touching anything but docs): job `lint` = `tools/check.sh --fast`; job
  `check` = `jekyll build --future --unpublished --strict_front_matter`, search index, lychee offline
  over `_site/**/*.html` (every internal link,
  image and `#fragment` must resolve); `tools/check-render.cjs` for the posts changed in the push
  (the 15 newest when only infrastructure changed; `published: false` posts are skipped, a non-200
  page fails; `workflow_dispatch` takes explicit slugs).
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
 
