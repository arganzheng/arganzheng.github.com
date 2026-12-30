#!/bin/bash
# usage: tools/series-build.sh <worktree|.> <series-key> <port> [tag]
#   tag = build dir suffix, default = key.
# Fast render build of one series: copies the checkout without _posts/.git/_site*/slides/moments,
# puts in only the posts of <series-key> (+ its overview), builds to $SB_ROOT/sb-<tag>/_site and
# starts a static server on 127.0.0.1:<port> unless one already answers there.
# Then e.g. `SITE=http://127.0.0.1:<port> node tools/check-render.cjs <slug>`.
# Exits 1 with the end of jekyll's output when the build fails.
# Env: SB_ROOT (default /tmp). Ruby comes from tools/env.sh.
set -e
if [ -z "$1" ] || [ -z "$2" ] || [ -z "$3" ]; then sed -n '2,9p' "$0"; exit 2; fi
WT=$(cd "$1" && pwd); KEY=$2; PORT=$3; TAG=${4:-$2}; B=${SB_ROOT:-/tmp}/sb-$TAG
. "$(dirname "$0")/env.sh"
mkdir -p "$B"
rsync -a --delete --exclude .git --exclude '_site*' --exclude _posts --exclude node_modules --exclude .jekyll-cache --exclude moments --exclude slides --exclude _drafts "$WT"/ "$B"/src/
mkdir -p "$B"/src/_posts
OV=$(ruby -ryaml -e 'puts YAML.load_file(ARGV[0])[ARGV[1]]["overview"].to_s.sub(%r{^/},"").sub(/\.html$/,"")' "$WT/_data/series.yml" "$KEY")
for f in "$WT"/_posts/*.md; do
  if grep -q "^series: *$KEY *$" "$f" || [[ "$f" == *"-$OV.md" ]]; then cp "$f" "$B"/src/_posts/; fi
done
ls "$B"/src/_posts | wc -l
cd "$B"/src
# A failed build leaves the previous _site in place, so go by jekyll's exit status and its "done in" line.
rc=0; out=$(jekyll build --future --unpublished --strict_front_matter -d "$B"/_site 2>&1) || rc=$?
if [ $rc -ne 0 ] || ! grep -q 'done in' <<<"$out"; then
  { grep -vE '^[[:space:]]+from ' <<<"$out" || true; } | tail -20 >&2  # without the Ruby backtrace
  echo "series-build: jekyll build failed (exit $rc); $B/_site is missing or stale" >&2
  exit 1
fi
grep -E 'done in|Error|Exception|error' <<<"$out"
test -f "$B"/_site/index.html
if ! curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/"; then nohup python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$B"/_site </dev/null >/dev/null 2>&1 & disown; sleep 1; fi
echo "SITE=http://127.0.0.1:$PORT"
