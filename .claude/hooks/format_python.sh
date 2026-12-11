#!/usr/bin/env bash
# PostToolUse: format and autofix the Python file Claude just edited.
# Remaining lint errors go back to Claude on stderr (exit 2).
f=$(jq -r '.tool_input.file_path // empty')
[[ "$f" == *.py && -f "$f" ]] || exit 0
uv run --quiet ruff format --quiet "$f"
out=$(uv run --quiet ruff check --fix --quiet "$f") || { echo "$out" >&2; exit 2; }
