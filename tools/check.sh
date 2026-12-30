#!/usr/bin/env bash
# The repository's checks, in two tiers.
#
#   tools/check.sh --fast   # seconds, no site build: the git pre-push hook, and a CI job
#   tools/check.sh          # = npm run check: --fast, then the site build and what needs its output
#   SKIP_LINKS=1 tools/check.sh   # full, without lychee
#
# .github/workflows/check.yml runs both tiers on every push and PR, plus the headless render check.
#
# Toolchain first (tools/env.sh --check): stops there when a tool is missing or the wrong version.
#
# --fast (run in parallel):
#   Liquid-looking {{ / {% inside code blocks not wrapped in {% raw %}
#   posts: front matter, Liquid syntax, includes, links to pages and images (tools/post-lint.rb)
#   deck speaker notes: every <aside> closes on its own slide
#   Q&A footnotes: every [^qN] marker has exactly one definition, numbered in reading order
#   glossary data; unit tests (tools/*.test.rb); step-through animations; figures of old versions
#   css/ and js/blog.min.js are exactly what less/ and js/*.js build to; Font Awesome subset
#   merge conflict markers left in a tracked file (they build fine and show up on the page); whitespace errors
# full, in addition:
#   jekyll build --future --unpublished --strict_front_matter -> _site-check (must print "done in";
#     unpublished too, so a hidden post cannot park an error that bites when it is published)
#   search index complete (meta = docs, 256 buckets)
#   lychee offline: every internal link / image / #fragment in _site-check resolves
set -uo pipefail
cd "$(dirname "$0")/.."
. tools/env.sh

mode=full
case "${1:-}" in --fast) mode=fast ;; '') ;; *) echo "usage: tools/check.sh [--fast]" >&2; exit 2 ;; esac

fail=0
step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
ok()   { printf '\033[32mok\033[0m  %s\n' "$1"; }
bad()  { printf '\033[31mFAIL\033[0m %s\n' "$1"; fail=1; }

step "Toolchain (tools/env.sh)"
blog_env_check || { bad "toolchain not usable, nothing was checked"; exit 1; }

# lint <title> <what to do when it fails> <command…>: start it now, report in order below.
# Output is shown only on failure, so a failing check always says what it found.
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
titles=() fixes=() pids=()
lint() {
  local n=${#pids[@]}
  titles+=("$1"); fixes+=("$2"); shift 2
  "$@" > "$tmp/$n" 2>&1 & pids+=($!)
}
# git grep: 0 found, 1 none, >1 error; a lone ======= is legal Markdown (setext heading)
no_conflicts() { git grep -nIE '^(<{7}|\|{7}|>{7})( |$)' | cut -c1-200; [ "${PIPESTATUS[0]}" = 1 ]; }
whitespace() { git diff --check && git diff --cached --check; }

lint "Plugin unit tests (tools/*.test.rb)"    "tools/run-tests.sh <file> reruns one"                       tools/run-tests.sh
lint "Posts: front matter, Liquid, links"     "fix the lines above; tools/post-lint.rb <file> reruns one"  bundle exec ruby tools/post-lint.rb
lint "js/blog.min.js is built from js/*.js"   "run: npm run js"                                            tools/build-js.sh --check
lint "css/ is built from less/"               "run: npm run css"                                           tools/build-css.sh --check
lint "Old versions of posts (_versions/)"     "run: tools/versions.py sync, and commit img/versions/"      python3 tools/versions.py check
lint "Step-through animations"                "fix the step table or regenerate the svg"                   python3 tools/anim-lint.py
lint "Q&A footnotes ([^qN])"                  "tools/qfootnotes.py --fix renumbers"                        python3 tools/qfootnotes.py --check
lint "Liquid in code blocks"                  "wrap the block in {% raw %} … {% endraw %}"                 python3 tools/liquid-scan.py
lint "Glossary data files"                    "fix _data/glossary*"                                        ruby tools/glossary-check.rb
lint "Font Awesome subset covers every icon"  "run: tools/fa-subset.py"                                    python3 tools/fa-subset.py --check
lint "Deck speaker notes (<aside>)"           "close every <aside> on its own slide"                       python3 tools/deck-lint.py --notes-only slides/*.md
lint "Merge conflict markers"                "resolve the merge conflict above"                         no_conflicts
lint "Whitespace"                             "git diff --check lists the lines"                           whitespace

echo
for n in "${!pids[@]}"; do
  if wait "${pids[$n]}"; then ok "${titles[$n]}"
  else tail -30 "$tmp/$n"; bad "${titles[$n]}: ${fixes[$n]}"; fi
done

if [ $mode = fast ]; then
  echo
  [ $fail = 0 ] && printf '\033[32mfast checks passed\033[0m (site build, #fragments, search index and rendering are checked by CI)\n' \
    || printf '\033[31msome checks failed\033[0m\n'
  exit $fail
fi

step "jekyll build --future --unpublished --strict_front_matter"
out=$(bundle exec jekyll build --future --unpublished --strict_front_matter -d _site-check 2>&1)  # bundle exec: bare `jekyll` activates the newest installed gems, not Gemfile.lock
if printf '%s' "$out" | grep -q 'done in'; then ok "$(printf '%s' "$out" | grep -o 'done in .*')"
else printf '%s\n' "$out" | tail -20; bad "jekyll build did not finish"; fi

step "Search index (_plugins/search_index.rb)"
idx=$(tools/search-index-check.sh _site-check) && ok "$idx" || bad "search index incomplete: $idx"

step "Internal links (lychee --offline)"
if [ "${SKIP_LINKS:-}" = 1 ]; then echo "skipped (SKIP_LINKS=1)"; skipped=" (internal links NOT checked)"
elif ! command -v lychee >/dev/null; then echo "skipped: lychee not found (https://lychee.cli.rs)"; skipped=" (internal links NOT checked)"
else
  lout=$(lychee --offline --root-dir "$PWD/_site-check" --include-fragments --exclude '/tags/?#' --exclude-path _site-check/slides --exclude-path '_site-check/versions/.*/[0-9-]+\.html$' --no-progress '_site-check/**/*.html' 2>&1)
  if [ $? -eq 0 ]; then ok "$(printf '%s' "$lout" | grep -E '^[0-9]+ Total' || echo 'all internal links resolve')"
  else printf '%s\n' "$lout" | grep -vE '^\s*$' | tail -30; bad "broken internal links"; fi
fi

echo
[ $fail = 0 ] && printf '\033[32mall checks passed%s\033[0m\n' "${skipped:-}" || printf '\033[31msome checks failed\033[0m\n'
exit $fail
