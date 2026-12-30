#!/usr/bin/env bash
# Local mirror of .github/workflows/check.yml — run before pushing.
#
#   tools/check.sh            # everything below
#   SKIP_LINKS=1 tools/check.sh   # skip lychee (the slow part)
#   npm run check             # same thing
#
# Installed as the git pre-push hook by `npm run hooks` (core.hooksPath=.githooks).
#
# 0. the toolchain itself (tools/env.sh --check): stops here when a tool is missing or the wrong version
# 0b. merge conflict markers left in a tracked file (they build fine and show up on the page)
# 1. Liquid-looking {{ / {% inside code blocks not wrapped in {% raw %}
#    (one such draft aborts the whole build, and _site silently stays stale under jekyll serve)
# 1b. Q&A footnotes: every [^qN] marker has exactly one definition, numbered in reading order
# 1c. tools/*.test.rb — unit tests of the _plugins/ text transforms (tools/run-tests.sh)
# 1d. step-through animations: img/in-post/*.steps.json ids exist in the svg next to it (tools/anim-lint.py)
# 1e. old versions of posts: the figures they show are kept (tools/versions.py check)
# 2. css/argan-blog{,.min}.css are exactly what less/ compiles to (npm run css)
# 3. js/blog.min.js is exactly what js/*.js bundle to (npm run js)
# 4. jekyll build --future --unpublished --strict_front_matter -> _site-check (must print "done in";
#    unpublished too, so a hidden post cannot park a Liquid error that bites when it is published)
# 5. search index under _site-check/search/ is complete (meta = docs, 256 buckets)
# 6. Font Awesome subset covers every icon in use
# 7. lychee offline: every internal link / image / #fragment in _site-check resolves
# 8. git diff --check (whitespace errors)
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh

fail=0
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
ok()   { printf '\033[32mok\033[0m  %s\n' "$1"; }
bad()  { printf '\033[31mFAIL\033[0m %s\n' "$1"; fail=1; }

step "Toolchain (tools/env.sh)"
blog_env_check || { bad "toolchain not usable, nothing was checked"; exit 1; }

step "Merge conflict markers"
conflicts=$(git grep -nIE '^(<{7}|\|{7}|>{7})( |$)'); rc=$?   # 0 found, 1 none, >1 git error; a lone ======= is legal Markdown (setext heading)
if [ "$rc" = 1 ]; then ok "no leftover <<<<<<< / >>>>>>> in tracked files"; else printf '%s\n' "$conflicts" | cut -c1-200; bad "resolve the merge conflict above"; fi

step "Liquid in code blocks"
python3 tools/liquid-scan.py && ok "no unescaped {{ / {% in code blocks" || bad "wrap the block in {% raw %} … {% endraw %}"

step "Slide speaker notes (<aside> closed on its own slide)"
python3 tools/deck-lint.py --notes-only slides/*.md >/dev/null && ok "every deck's <aside> notes open and close on one slide" || { python3 tools/deck-lint.py --notes-only slides/*.md | tail -20; bad "unclosed / stray <aside> in a deck — see above"; }

step "Q&A footnotes ([^qN] ↔ [^qN]:)"
python3 tools/qfootnotes.py --check >/dev/null && ok "every [^qN] has one definition, numbered in reading order" || { python3 tools/qfootnotes.py --check | tail -20; bad "q footnotes inconsistent — see above (tools/qfootnotes.py --fix renumbers)"; }

step "glossary data files"
ruby tools/glossary-check.rb && ok "glossary terms consistent and reachable" || bad "glossary-check failures — see above"

step "Plugin unit tests (tools/*.test.rb)"
tools/run-tests.sh && ok "all test suites pass" || bad "a plugin test failed — see above (tools/run-tests.sh <file> reruns one)"

step "Step-through animations (img/in-post/*.steps.json)"
python3 tools/anim-lint.py && ok "every step table matches its svg and is used by a post" || bad "fix the step table or regenerate the svg — see above"

step "Old versions of posts (_versions/)"
python3 tools/versions.py check && ok "every snapshot still has its figures and its new post" || bad "run: tools/versions.py sync, and commit img/versions/ — see above"

step "css/ is built from less/"
tools/build-css.sh --check >/dev/null 2>&1 && ok "css/argan-blog{,.min}.css match less/" || bad "css/ is stale or hand-edited — run: npm run css"

step "js/blog.min.js is built from js/*.js"
tools/build-js.sh --check >/dev/null 2>&1 && ok "js/blog.min.js matches its sources" || bad "js/blog.min.js is stale — run: npm run js"

step "jekyll build --future --unpublished --strict_front_matter"
out=$(bundle exec jekyll build --future --unpublished --strict_front_matter -d _site-check 2>&1)  # bundle exec: bare `jekyll` activates the newest installed gems, not Gemfile.lock
if printf '%s' "$out" | grep -q 'done in'; then ok "$(printf '%s' "$out" | grep -o 'done in .*')"
else printf '%s\n' "$out" | tail -20; bad "jekyll build did not finish"; fi

step "Search index (_plugins/search_index.rb)"
posts=$(python3 -c 'import json;print(len(json.load(open("_site-check/search/meta.json"))))' 2>/dev/null || echo 0)
docs=$(ls _site-check/search/doc 2>/dev/null | wc -l | tr -d ' ')
if [ "$posts" -gt 0 ] && [ "$posts" = "$docs" ] && [ "$(ls _site-check/search/idx 2>/dev/null | wc -l | tr -d ' ')" = 256 ]; then ok "$posts posts, 256 buckets"
else bad "search index incomplete: meta=$posts docs=$docs"; fi

step "Font Awesome subset"
python3 tools/fa-subset.py --check >/dev/null 2>&1 && ok "subset covers every icon" || bad "icons missing from subset — run tools/fa-subset.py"

step "Internal links (lychee --offline)"
if [ "${SKIP_LINKS:-}" = 1 ]; then echo "skipped (SKIP_LINKS=1)"; skipped=" (internal links NOT checked)"
elif ! command -v lychee >/dev/null; then echo "skipped: lychee not found (https://lychee.cli.rs)"; skipped=" (internal links NOT checked)"
else
  lout=$(lychee --offline --root-dir "$PWD/_site-check" --include-fragments --exclude '/tags/?#' --exclude-path _site-check/slides --exclude-path '_site-check/versions/.*/[0-9-]+\.html$' --no-progress '_site-check/**/*.html' 2>&1)
  if [ $? -eq 0 ]; then ok "$(printf '%s' "$lout" | grep -E '^[0-9]+ Total' || echo 'all internal links resolve')"
  else printf '%s\n' "$lout" | grep -vE '^\s*$' | tail -30; bad "broken internal links"; fi
fi

step "git diff --check"
git diff --check && git diff --cached --check && ok "no whitespace errors" || bad "whitespace errors"

echo
[ $fail = 0 ] && printf '\033[32mall checks passed%s\033[0m\n' "${skipped:-}" || printf '\033[31msome checks failed\033[0m\n'
exit $fail
