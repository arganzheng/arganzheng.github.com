#!/usr/bin/env bash
# Detect this machine's tools and write ~/.config/argan-blog/env (see tools/env.example).
#
#   npm run setup              # write it, then verify; refuses to replace an existing file
#   npm run setup -- --force   # detect again (the old file is kept as env.bak)
#
# Only tools that run and have the right version are accepted. The candidate locations below
# are guesses to probe, not settings: a tool elsewhere is found when it is on PATH.
set -uo pipefail
. "$(dirname "$0")/env.sh"

if [ -f "$BLOG_ENV_FILE" ] && [ "${1:-}" != --force ]; then
  echo "$BLOG_ENV_FILE exists; use: npm run setup -- --force"; echo; blog_env_check; exit
fi

shopt -s nullglob
first() { # <test function> <candidate>...
  local t=$1 c; shift
  for c in "$@"; do [ -n "$c" ] && [ -x "$c" ] && "$t" "$c" && { printf '%s' "$c"; return 0; }; done
  return 1
}
runs() { "$1" --version >/dev/null 2>&1; }
any()  { [ -x "$1" ]; }

ruby=$(first blog_ruby_ok "$(type -P ruby)" "$HOME"/.local/ruby-*/bin/ruby /opt/homebrew/opt/ruby/bin/ruby \
  /usr/local/opt/ruby/bin/ruby "$HOME"/.rbenv/versions/*/bin/ruby "$HOME"/.asdf/installs/ruby/*/bin/ruby "$HOME"/.rubies/*/bin/ruby)
node=$(first blog_node_ok "$(type -P node)" "$HOME"/.nvm/versions/node/*/bin/node /opt/homebrew/bin/node /usr/local/bin/node)
lychee=$(first runs "$(type -P lychee)" "$HOME/.local/bin/lychee" /opt/homebrew/bin/lychee /usr/local/bin/lychee "$HOME/.cargo/bin/lychee")
pyft=$(first any "$(type -P pyftsubset)" "$HOME"/.local/share/*/bin/pyftsubset "$HOME"/Library/Python/*/bin/pyftsubset)

path=
add() { [ -n "$1" ] && [ -d "$1" ] || return 0; case ":$path:" in *":$1:"*) ;; *) path="${path:+$path:}$1" ;; esac; }
if [ -n "$ruby" ]; then add "$(dirname "$ruby")"; add "$("$ruby" -e 'print Gem.bindir')"; fi
[ -n "$node" ] && add "$(dirname "$node")"
[ -n "$lychee" ] && add "$(dirname "$lychee")"

mkdir -p "$(dirname "$BLOG_ENV_FILE")"
[ -f "$BLOG_ENV_FILE" ] && cp "$BLOG_ENV_FILE" "$BLOG_ENV_FILE.bak"
{
  echo "# Written by tools/setup-env.sh; what the settings mean: tools/env.example in the blog repo."
  printf 'BLOG_PATH=%q\nPYFTSUBSET=%q\n' "$path" "$pyft"
} > "$BLOG_ENV_FILE"
echo "wrote $BLOG_ENV_FILE"; echo
exec "$(dirname "$0")/env.sh" --check
