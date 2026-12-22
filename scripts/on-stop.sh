#!/usr/bin/env bash
# on-stop.sh — Claude Code Stop hook: Claude cannot finish while scripts/check.sh fails.
# Copied to scripts/on-stop.sh by the project-architecture skill (§9). Don't patch a
# project's copy; change the template and run test-on-stop.sh.
#
#   check passes            exit 0, Claude stops
#   check fails             exit 2, Claude gets the output and keeps working
#   third failure in a row  exit 0 with a warning to the owner, so a check that cannot
#                           pass does not hold the session forever
#   no file changed since Claude was last allowed to stop: the check is not run again
#   no scripts/check.sh     exit 0 (nothing to check yet)
#
# "Changed" covers tracked and untracked files, not ignored ones, so build output that
# changes on every run must be gitignored or the check runs at the end of every turn.
# ON_STOP_TIMEOUT: seconds the check may take (default 300).
MAX_TRIES=3
TIMEOUT="${ON_STOP_TIMEOUT:-300}"

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
[ -f scripts/check.sh ] || exit 0
input="$(cat)"

gitdir="$(git rev-parse --absolute-git-dir 2>/dev/null)"
if [ -n "$gitdir" ]; then
  state="$gitdir/claude-on-stop"
else # not a git repository: no way to tell what changed, so only the tries are remembered
  state="${TMPDIR:-/tmp}/claude-on-stop-$(printf '%s' "$PWD" | cksum | cut -d' ' -f1)"
fi
mkdir -p "$state" || exit 0

# One hash for the whole working tree, made by staging everything into a throwaway index.
# Empty when it cannot be made, which means "always run the check".
fingerprint() {
  [ -n "$gitdir" ] || return 0
  local idx="$state/index.tmp" tree=""
  rm -f "$idx"
  [ -f "$gitdir/index" ] && cp "$gitdir/index" "$idx"
  GIT_INDEX_FILE="$idx" git add -A >/dev/null 2>&1 &&
    tree="$(GIT_INDEX_FILE="$idx" git write-tree 2>/dev/null)"
  rm -f "$idx"
  printf '%s' "$tree"
}

before="$(fingerprint)"
if [ -n "$before" ] && [ "$before" = "$(cat "$state/tree" 2>/dev/null)" ]; then
  if [ "$(cat "$state/result" 2>/dev/null)" = failed ]; then
    echo '{"systemMessage":"on-stop: scripts/check.sh was failing when Claude last stopped, and no file has changed since."}'
  fi
  exit 0
fi

# Failures are counted only while Claude is continuing because this hook sent it back.
fails=0
if grep -qE '"stop_hook_active"[[:space:]]*:[[:space:]]*true' <<<"$input"; then
  fails="$(cat "$state/fails" 2>/dev/null)"; fails="${fails:-0}"
fi

# Windows has its own timeout.exe with other arguments; use only the coreutils one.
if timeout --version >/dev/null 2>&1; then
  out="$(timeout "$TIMEOUT" bash scripts/check.sh 2>&1)"; rc=$?
  [ "$rc" -eq 124 ] && out="$out
scripts/check.sh timed out after ${TIMEOUT}s."
else
  out="$(bash scripts/check.sh 2>&1)"; rc=$?
fi

# The tree is remembered only when Claude is allowed to stop, and is taken after the check
# so files the check itself wrote are included.
if [ "$rc" -eq 0 ]; then
  fingerprint > "$state/tree"; echo passed > "$state/result"; rm -f "$state/fails"
  exit 0
fi

fails=$((fails + 1))
if [ "$fails" -ge "$MAX_TRIES" ]; then
  fingerprint > "$state/tree"; echo failed > "$state/result"; rm -f "$state/fails"
  echo "{\"systemMessage\":\"on-stop: scripts/check.sh still fails after $MAX_TRIES tries. Claude was allowed to stop; the work is not verified.\"}"
  exit 0
fi
echo "$fails" > "$state/fails"
rm -f "$state/tree" "$state/result"
{
  echo "scripts/check.sh failed (try $fails of $MAX_TRIES). Fix the cause; never weaken the check or a test to make it pass."
  tail -n 100 <<<"$out"
} >&2
exit 2
