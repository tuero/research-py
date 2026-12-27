#!/usr/bin/env bash
# Run every check CI runs, locally, and print one summary at the end.
#
#   tools/check.sh            format and fix first, then check everything
#   tools/check.sh --no-fix   check only, changing nothing (exactly what CI does)
#   tools/check.sh --no-tests --no-docs   leave out the tests, the docs build, or both
#
# Every step runs even if an earlier one fails, so one run shows all the problems.
# Exits 0 only when everything passed.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

fix=1 tests=1 docs=1
for arg in "$@"; do
    case "$arg" in
        --no-fix) fix=0 ;;
        --no-tests) tests=0 ;;
        --no-docs) docs=0 ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

if [[ -t 1 ]]; then
    interactive=1
    green=$'\e[32m' red=$'\e[31m' yellow=$'\e[33m' bold=$'\e[1m' reset=$'\e[0m'
else
    interactive=0  # Piped or in CI: no colours, no live redrawing
    green="" red="" yellow="" bold="" reset=""
fi
exec 3>&1 # The terminal, for drawing progress while a step's own output goes to its log

names=() results=() times=()
log=$(mktemp -d)
trap 'rm -rf "$log"' EXIT

# step NAME COMMAND...: run quietly, keep the output, record pass or fail and the duration
step() {
    local name=$1
    shift
    printf '%s%-12s%s ' "$bold" "$name" "$reset"
    local started=$SECONDS
    if "$@" >"$log/${#names[@]}" 2>&1; then
        results+=(pass)
        ((interactive)) && printf '\r\e[K%s%-12s%s ' "$bold" "$name" "$reset" # Clear any bar
        printf '%spassed%s' "$green" "$reset"
    else
        results+=(fail)
        ((interactive)) && printf '\r\e[K%s%-12s%s ' "$bold" "$name" "$reset"
        printf '%sFAILED%s' "$red" "$reset"
    fi
    names+=("$name")
    times+=($((SECONDS - started)))
    printf ' (%ss)\n' "${times[-1]}"
}

# The test step: pytest in the background, with a bar redrawn from what the
# tools/pytest_progress.py plugin reports (done, total, failed)
run_tests() {
    local progress="$log/progress"
    PYTHONPATH=tools PYTEST_PROGRESS_FILE="$progress" \
        uv run --frozen pytest -q -p pytest_progress &
    local pid=$! width=30 done total failed filled bar
    while kill -0 "$pid" 2>/dev/null; do
        if ((interactive)) && read -r done total failed <"$progress" 2>/dev/null && ((total)); then
            filled=$((done * width / total))
            printf -v bar '%*s' "$filled" ""
            bar=${bar// /█}
            printf -v rest '%*s' "$((width - filled))" ""
            bar+=${rest// /░}
            printf '\r\e[K%s%-12s%s %s %d/%d' "$bold" "tests" "$reset" "$bar" "$done" "$total" >&3
            ((failed)) && printf '  %s%d failed%s' "$red" "$failed" "$reset" >&3
        fi
        sleep 0.2
    done
    wait "$pid"
}

# Fingerprint of every uncommitted change (tracked diffs and untracked files), to tell whether
# the fixers changed anything
snapshot() {
    {
        git diff --no-ext-diff
        git ls-files --others --exclude-standard -z | xargs -0r sha1sum
    } 2>/dev/null | sha1sum
}
before=$(snapshot)

if ((fix)); then
    step "format" uv run --frozen ruff format
    step "lint" uv run --frozen ruff check --fix
else
    step "format" uv run --frozen ruff format --check
    step "lint" uv run --frozen ruff check
fi
step "types" uv run --frozen ty check
((tests)) && step "tests" run_tests
if ((docs)); then
    step "docs" uv run --frozen --only-group docs zensical build --clean --strict
    rm -rf site
fi

# Show the output of anything that failed
failed=0
for i in "${!names[@]}"; do
    if [[ ${results[i]} == fail ]]; then
        failed=1
        printf '\n%s--- %s ---%s\n' "$red" "${names[i]}" "$reset"
        tail -n 40 "$log/$i"
    fi
done

echo
if ((fix)) && [[ "$(snapshot)" != "$before" ]]; then
    printf '%sFormatting or lint fixes changed files; review and commit them before pushing:%s\n' \
        "$yellow" "$reset"
    git status --short
    echo
fi

if ((failed)); then
    printf '%s%sChecks failed.%s\n' "$bold" "$red" "$reset"
    exit 1
fi
printf '%s%sAll checks passed.%s\n' "$bold" "$green" "$reset"
