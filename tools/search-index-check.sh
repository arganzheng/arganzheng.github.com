#!/usr/bin/env bash
# The search index of a built site is complete (_plugins/search_index.rb): one doc per meta entry,
# 256 buckets. Usage: tools/search-index-check.sh <site dir>
set -uo pipefail
posts=$(python3 -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$1/search/meta.json" 2>/dev/null || echo 0)
docs=$(ls "$1/search/doc" 2>/dev/null | wc -l | tr -d ' ')
buckets=$(ls "$1/search/idx" 2>/dev/null | wc -l | tr -d ' ')
echo "meta=$posts docs=$docs buckets=$buckets"
[ "$posts" -gt 0 ] && [ "$posts" = "$docs" ] && [ "$buckets" = 256 ]
