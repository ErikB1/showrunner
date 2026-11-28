#!/usr/bin/env bash
want="$(cd "$(dirname "$0")/.." && pwd)/.claude-sr"
have="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
[ "$(realpath -m "$have")" = "$(realpath -m "$want")" ] && exit 0
msg="WRONG CLAUDE CONFIG for this repo: $have (expected $want). Exit and start 'claude' inside the repo (or 'claude-sr')."
json() { python3 -c 'import json,sys;print(json.dumps(sys.stdin.read()))'; }
printf '{"systemMessage": %s, "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": %s}}\n' \
  "$(printf '%s' "$msg" | json)" \
  "$(printf '%s Do not do any work in this session and do not write memory: tell the user this first.' "$msg" | json)"
