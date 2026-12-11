#!/usr/bin/env bash
# Stop: refuse to finish a turn with lint or tests red. Runs only when tracked
# Python differs from the last green run, so a turn that touched no code costs nothing.
cd "$CLAUDE_PROJECT_DIR" || exit 0
stamp=.git/claude-gate-green
key=$( { git diff HEAD -- '*.py' '*.toml'; git ls-files -o --exclude-standard -- '*.py' | xargs -r cat; } | sha1sum)
[[ -f $stamp && $(cat $stamp) == "$key" ]] && exit 0
if ! out=$(uv run --quiet ruff check . 2>&1 && uv run --quiet ruff format --check . 2>&1); then
  echo "Lint is red, fix before finishing:" >&2; echo "$out" | tail -20 >&2; exit 2
fi
if ! out=$(uv run --quiet pytest -q -p no:cacheprovider 2>&1); then
  echo "Tests are red, fix before finishing:" >&2
  echo "$out" | grep -E '^(FAILED|ERROR)|passed|failed' | tail -20 >&2; exit 2
fi
echo "$key" > $stamp
