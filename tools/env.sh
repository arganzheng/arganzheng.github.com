#!/usr/bin/env bash
# Puts this machine's toolchain on PATH. The one place that knows where tools live:
# no other script, hook or npm script may contain a machine-specific path.
#
#   . tools/env.sh             # from a bash script: load the config
#   tools/env.sh <cmd> [args]  # run one command with it
#   tools/env.sh --check       # verify the tools and their versions; says what to fix
#
# Config: ~/.config/argan-blog/env (override: BLOG_ENV=<file>), written by `npm run setup`,
# documented in tools/env.example. It is outside the repo because it differs per machine and
# every worktree must see it. Without the file PATH is used as it is (CI).

BLOG_ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BLOG_ENV_FILE=${BLOG_ENV:-${XDG_CONFIG_HOME:-$HOME/.config}/argan-blog/env}

if [ -f "$BLOG_ENV_FILE" ]; then
  set -a; . "$BLOG_ENV_FILE"; set +a
fi
if [ -n "${BLOG_PATH:-}" ]; then
  case "$PATH" in "$BLOG_PATH":*) ;; *) export PATH="$BLOG_PATH:$PATH" ;; esac
fi

# A linked worktree has no node_modules: borrow the main checkout's when both lock the same versions.
blog_node_modules() {
  local main
  [ -e "$BLOG_ROOT_DIR/node_modules" ] && return 0
  main=$(cd "$BLOG_ROOT_DIR" && cd "$(git rev-parse --git-common-dir 2>/dev/null)/.." 2>/dev/null && pwd) || return 1
  [ -d "$main/node_modules" ] && cmp -s "$main/package-lock.json" "$BLOG_ROOT_DIR/package-lock.json" || return 1
  ln -s "$main/node_modules" "$BLOG_ROOT_DIR/node_modules"
}

# The versions CI uses are the reference: same major, not older.
blog_want() { sed -n "s/.*$1-version: *'\([0-9.]*\)'.*/\1/p" "$BLOG_ROOT_DIR/.github/workflows/check.yml" | head -1; }
blog_ruby_ok() { "$1" -e 'v, w = ARGV.map { |s| Gem::Version.new(s) }; exit(v >= w && v.segments[0] == w.segments[0])' "$("$1" -e 'print RUBY_VERSION')" "$(blog_want ruby)" 2>/dev/null; }
blog_node_ok() { "$1" -e 'process.exit(+process.versions.node.split(".")[0] >= +process.argv[1] ? 0 : 1)' "$(blog_want node)" 2>/dev/null; }

blog_env_check() {
  local bad=0 dir IFS_OLD=$IFS
  say() { printf '  %-10s %s\n' "$1" "$2"; }
  no()  { printf '  %-10s FAIL %s\n' "$1" "$2"; bad=1; }
  [ -f "$BLOG_ENV_FILE" ] && say config "$BLOG_ENV_FILE" || say config "none ($BLOG_ENV_FILE), using PATH"
  IFS=:
  for dir in ${BLOG_PATH:-}; do [ -d "$dir" ] || no config "BLOG_PATH names a missing directory: $dir"; done
  IFS=$IFS_OLD
  if ! command -v ruby >/dev/null; then no ruby "not found"
  elif ! blog_ruby_ok ruby; then no ruby "$(ruby -e 'print RUBY_VERSION') at $(command -v ruby), need $(blog_want ruby)"
  else
    say ruby "$(ruby -e 'print RUBY_VERSION')  $(command -v ruby)"
    if (cd "$BLOG_ROOT_DIR" && bundle check >/dev/null 2>&1); then say gems "Gemfile.lock satisfied"
    else no gems "not installed for this Ruby: tools/env.sh bundle install"; fi
  fi
  if ! command -v node >/dev/null; then no node "not found"
  elif ! blog_node_ok node; then no node "$(node -v) at $(command -v node), need $(blog_want node) or newer"
  else say node "$(node -v)  $(command -v node)"; fi
  if blog_node_modules; then say packages "node_modules present"; else no packages "node_modules missing: npm install"; fi
  command -v python3 >/dev/null && say python3 "$(command -v python3)" || no python3 "not found"
  command -v lychee >/dev/null && say lychee "$(command -v lychee)" || say lychee "not found (optional): internal links will not be checked"
  [ $bad = 0 ] || printf '\nFix the lines above. Wrong or missing path: `npm run setup%s` detects the tools and writes\n%s (or edit it by hand, see tools/env.example).\n' "$([ -f "$BLOG_ENV_FILE" ] && echo ' -- --force')" "$BLOG_ENV_FILE"
  return $bad
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    --check) blog_env_check ;;
    '') sed -n '2,12s/^# \{0,1\}//p' "$0"; exit 2 ;;
    *) exec "$@" ;;
  esac
fi
