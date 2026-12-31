# Revising posts and the PR review workflow

Read when: revising posts after reader feedback, or when the user asks for a PR / side-by-side
review of a content change.

## Default: commit to `master`

- Content revisions (reader feedback, a `待修订` issue, a sweep over a series) are committed
  straight to `master` and pushed. The user checks the live site.
- Before pushing: `npm run check:fast` (`npm run check` for plugin / layout changes), plus `tools/check-render.cjs` for posts with diagrams.
- Reply on each Discussion comment / Issue with what changed. Each commit message lists the reader
  signals it answers.
- If the user's checkout is dirty in a file you need: work in a separate worktree and fast-forward
  `master` afterwards. Never edit their working tree.
- After each batch, give the user a few 改前 | 改后 screenshots of changed passages: old side built
  from a worktree of the base commit, new side a fresh build of HEAD, both served on `127.0.0.1`
  (the CDP Chrome zooms `localhost`). The user cannot open local files: serve an index page of the
  PNGs and show it the way the user's global rules say. Every item states 修改前 / 修改后 /
  改了什么 / 为什么改; the report lists results, leftovers and open questions.

## Keep the old version before a large rewrite

- Before rewriting, splitting, merging or taking down a post: `tools/versions.py save <slug> --note
  "<why it is replaced>"` (`--of a,b` when several posts replace it; `retire` to take it down).
  Commit it with the rewrite. Small edits need no snapshot.
- With the rewrite, write `_data/compare/<slug>/<date>.yml` (format: `_plugins/versions.rb`):
  `changes` = the before / after items of the report; screenshots (WebP) only for the key ones: the
  mainline figure and the few changes that cannot be judged from text, the other items leave
  `old` / `new` out; `removed` = everything
  the new text dropped or moved, one row each, with where it is now. Get the candidates from
  `ruby tools/versions-diff.rb <slug>/<date>`, then check each one by reading: never paste the list.
  Useful content that is nowhere any more is 漏了: put it back or ask. Give the user
  `/versions/<slug>/<date>/compare.html` with the report.
- Published site too large (GitHub Pages limit: 1 GB; `du -sm _site`): delete the oldest
  `img/versions/<slug>/<date>/compare/` folders and set `shots_removed: <commit that has them>` in
  their `_data/compare` file. Keep versions the user has not looked at yet.
- Figures edited or deleted: `tools/versions.py sync`, same commit.
- `version_commit` must be on GitHub, or CI's `versions.py check` fails: save with
  `--ref origin/master`, or after a rebase point it at the rebased commit.
- Bring one back: `tools/versions.py restore <slug>/<date>` (today's text is saved first). For one
  passage or figure, copy it from `_versions/<slug>/<date>.md`.

## PR workflow (only when the user asks for a review)

1. Separate worktree: `git worktree add ../arganzheng.github.com-rev-<topic> -b rev/<topic>`.
   Commit there, `gh pr create`; the PR body is the summary plus the sources (passages / issues /
   instructions).
2. Every changed section gets a reason. Write `.review/notes.md` (gitignored):
   `## _posts/<file>.md`, then `### <h2/h3 title>` + the reason (what was wrong, what the change
   does, which reader signal it answers); text before the first `###` is a file-level note. Run
   `tools/review.py <PR#> --notes .review/notes.md`: it posts one review with a comment on the
   first changed line of each section and prints changed sections with no note (non-zero exit).
   Fix those before handing over.
3. The user runs `npm run review -- <PR#>`, comments per section from the rendered page (→ PR line
   comments), approves or requests changes.
4. Read the threads (`gh api graphql` `reviewThreads`, or the page), reply on each with 采纳（见
   commit …）or 不采纳 + why, push, tell the user to re-run the page. Merge = publish.

Anchor rule shared by notes and the user's comments: section → first hunk under that heading,
`RIGHT` side, `LEFT` for pure deletions.

## `tools/review.py` (= `npm run review --`)

- Arguments: `<PR#>` (merge-base..head, fetches `pull/N/head`), `A..B`, one commit (`X^..X`), or
  none (working tree vs HEAD).
- Builds both sides with `--future --unpublished --drafts` (~20 s per side): worktrees in
  `/tmp/blog-review/<sha>`, output cached in `_site-review/<sha>/`; the working tree is always
  rebuilt.
- Cuts each changed post's article out between the `<!-- article -->` / `<!-- /article -->`
  markers that the three post layouts emit. Keep those markers.
- Diff granularity: word-level for prose (`\( \)` / `\[ \]` math is one token), line-level for code
  / Mermaid (plus rendered diagrams), row/cell for tables, item for lists; a block changed > 60 %
  shows as old | new.
- Pages go to `<head build>/_review/`, served at `http://localhost:4100/`. The page reuses the
  built post's `<head>` and loads only `code-tokens.js` and `inline-popups.js`, not `blog.min.js`.
- In PR mode the server answers `POST /_api/comment` (new line comment or `reply_to`) and
  `POST /_api/review` (`gh pr review --approve|--request-changes`) through the local `gh` login.
