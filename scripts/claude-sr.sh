#!/usr/bin/env bash
# Start Claude Code for this repo on its own config folder (login, memory, sessions, settings).
repo="$(cd "$(dirname "$0")/.." && pwd)"
export CLAUDE_CONFIG_DIR="$repo/.claude-sr"
exec "$(command -v claude)" "$@"
