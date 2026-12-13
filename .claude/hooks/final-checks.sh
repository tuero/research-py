#!/usr/bin/env bash
# Claude Code Stop hook: before Claude ends its turn, run the full suite (tools/check.sh: format,
# lint, ty, tests, strict docs build) on any uncommitted changes.
#
# Exit 0: nothing changed since the last passing run, or everything passed.
# Exit 2: something failed; the output goes to Claude, which keeps working to fix it.
#
# The fingerprint of the last passing tree is kept in .git/, so a turn that changes nothing
# (such as answering a question) costs nothing. If a run fails and Claude stops again without
# changing anything, the hook lets it stop rather than loop; Claude then reports the failure.
set -uo pipefail

input=$(cat)
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 0

# Every uncommitted change, staged or not, plus untracked files
fingerprint() {
    {
        git rev-parse HEAD
        git diff HEAD --no-ext-diff
        git ls-files --others --exclude-standard -z | xargs -0r sha1sum
    } 2>/dev/null | sha1sum | cut -d' ' -f1
}

[[ -z "$(git status --porcelain 2>/dev/null)" ]] && exit 0 # Clean tree: nothing to check

state=$(git rev-parse --git-path claude-checks)
current=$(fingerprint)
last_status="" last_print=""
[[ -f "$state" ]] && read -r last_status last_print <"$state"

[[ "$last_status" == pass && "$last_print" == "$current" ]] && exit 0
if [[ "$last_status" == fail && "$last_print" == "$current" ]] &&
    [[ "$(jq -r '.stop_hook_active // false' <<<"$input")" == true ]]; then
    exit 0 # Already reported, and nothing has changed since: don't loop
fi

output=$(tools/check.sh 2>&1)
status=$?
after=$(fingerprint) # Formatting fixes may have changed files

if ((status == 0)); then
    echo "pass $after" >"$state"
    exit 0
fi
echo "fail $after" >"$state"
{
    echo "tools/check.sh failed on the uncommitted changes. Fix these before finishing, or, if"
    echo "they cannot be fixed, tell the user which checks fail and why."
    echo
    echo "$output"
} >&2
exit 2
