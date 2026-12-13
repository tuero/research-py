#!/usr/bin/env bash
# Claude Code PostToolUse hook: after Claude edits a Python file in this repo, format and lint
# that file and type-check the project, using the tool versions pinned in uv.lock.
#
# Exit 0: clean (formatting and safe lint fixes are applied silently).
# Exit 2: problems remain; stderr is shown to Claude so it fixes them before moving on.
set -uo pipefail

file=$(jq -r '.tool_response.filePath // .tool_input.file_path // empty')
root=$(cd "$(dirname "$0")/../.." && pwd)

# Only Python files inside this repository
[[ "$file" == *.py && "$file" == "$root"/* && -f "$file" ]] || exit 0
cd "$root" || exit 0

uv run --frozen --quiet ruff format --quiet "$file"
lint=$(uv run --frozen --quiet ruff check --fix --quiet --output-format concise "$file" 2>&1)
lint_status=$?
types=$(uv run --frozen --quiet ty check --output-format concise 2>&1)
types_status=$?

if (( lint_status != 0 || types_status != 0 )); then
    {
        echo "Checks failed after editing ${file#"$root"/}:"
        (( lint_status != 0 )) && printf '\n[ruff]\n%s\n' "$lint"
        (( types_status != 0 )) && printf '\n[ty]\n%s\n' "$types"
    } >&2
    exit 2
fi
exit 0
