#!/usr/bin/env bash
# check-docs.sh — keep always-loaded Claude docs lean. Exit 2 on any violation.
# Limits are deliberate. Raising one needs the owner's explicit approval; trim instead.
# This is a copy of ~/.claude/skills/project-architecture/templates/check-docs.sh.
# Do not edit it here. If the check itself is wrong, tell the owner; the fix goes in the
# template, where its tests are, and is then copied back into projects.
MAX_CLAUDE_LINES=250;   MAX_CLAUDE_BYTES=15000
MAX_PROGRESS_LINES=150; MAX_PROGRESS_BYTES=9000
MAX_LOCAL_LINES=40;     MAX_LOCAL_BYTES=2000
MAX_RULE_LINES=60;      MAX_RULE_BYTES=3000
MAX_PHASE_LINES=150;    MAX_PHASE_BYTES=9000  # a phase must fit in one session; split it instead
MAX_LINE_CHARS=600      # one huge line is a paragraph hiding from the line limit
MAX_LOADED_BYTES=24000  # everything loaded in every session, combined (see the end)

cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)" || exit 2
shopt -s globstar nullglob
fail=0
err() { echo "check-docs: $*" >&2; fail=1; }

check() { # file max_lines max_bytes
  [ -f "$1" ] || return 0
  local l b long
  l=$(awk 'END { print NR }' "$1"); b=$(wc -c < "$1")  # NR counts a last line with no newline
  [ "$l" -le "$2" ] || err "$1 has $l lines (limit $2)"
  [ "$b" -le "$3" ] || err "$1 is $b bytes (limit $3)"
  long=$(awk -v m="$MAX_LINE_CHARS" 'length($0) > m {printf "%d ", NR}' "$1")
  [ -z "$long" ] || err "$1 has lines over $MAX_LINE_CHARS chars: $long"
}

[ -f CLAUDE.md ] || err "CLAUDE.md is missing"
check CLAUDE.md          "$MAX_CLAUDE_LINES"   "$MAX_CLAUDE_BYTES"
check CLAUDE.local.md    "$MAX_LOCAL_LINES"    "$MAX_LOCAL_BYTES"
check docs/PROGRESS.md   "$MAX_PROGRESS_LINES" "$MAX_PROGRESS_BYTES"
for f in .claude/rules/**/*.md; do check "$f" "$MAX_RULE_LINES" "$MAX_RULE_BYTES"; done
for f in docs/phases/*.md; do check "$f" "$MAX_PHASE_LINES" "$MAX_PHASE_BYTES"; done

# No history in CLAUDE.md: dates, amendment notes, status/changelog sections.
# A line whose date is not history (an API version, a licence date) may carry the marker
# "check-docs:allow-date". It exempts that line from the date check only.
if [ -f CLAUDE.md ]; then
  mon='(January|February|March|April|May|June|July|August|September|October|November|December)'
  date_re="[0-9]{4}-[0-9]{2}-[0-9]{2}|\b[0-9]{1,2} $mon [0-9]{4}|\b$mon [0-9]{1,2},? [0-9]{4}"
  note_re='\b(Added|Amended|Amendment|Clarification|Updated|Changed) \(?(on |in )?[0-9]{4}'
  # Headings that are only a history word, not headings that contain one ("HTTP status codes").
  head_re='^#+ *((Project|Current|Recent|Latest) )?(Status|Status updates?|Changelog|Change log|History|Session log|Update log|Amendments?|Recent changes)[[:space:]:]*$'
  hits=$( { grep -nE "$date_re" CLAUDE.md | grep -v 'check-docs:allow-date'
            grep -nE "$note_re" CLAUDE.md
            grep -niE "$head_re" CLAUDE.md; } | sort -t: -k1,1n -u | cut -c1-80)
  [ -z "$hits" ] || err "CLAUDE.md contains history (move it to PROGRESS.md, docs/decisions/ or git):
$hits
If a flagged date is not history (an API version, a licence date), add
<!-- check-docs:allow-date --> to that line. Never use it to keep a dated note."
fi

# Total always-loaded size: CLAUDE.md, CLAUDE.local.md, every rule with no paths: scope,
# and every file those import. As in Claude Code, an import is @path at the start of a line
# or after a space, outside code blocks and backticks, followed up to 5 files deep.
total=0; seen=$'\n'
imports() { # file: print each @path in it, without the @
  awk '/^[[:space:]]*(```|~~~)/ { fence = !fence; next }
       fence { next }
       { gsub(/`[^`]*`/, ""); n = split($0, w, /[[:space:]]+/)
         for (i = 1; i <= n; i++) if (w[i] ~ /^@./) print substr(w[i], 2) }' "$1"
}
load() { # file depth: add the file and everything it imports to the total, once each
  local f="$1" dir key imp c p
  dir=$(cd "$(dirname "$f")" && pwd -P) || return 0
  key="$dir/$(basename "$f")"
  case "$seen" in *$'\n'"$key"$'\n'*) return 0 ;; esac
  seen="$seen$key"$'\n'
  total=$((total + $(wc -c < "$f")))
  [ "$2" -lt 5 ] || return 0
  while read -r imp; do
    c="$imp"
    while [ ! -f "$(target "$dir" "$c")" ] && [[ "$c" =~ [.,\;:\)]$ ]]; do c="${c%?}"; done
    p=$(target "$dir" "$c")
    if [ -f "$p" ]; then load "$p" $(($2 + 1))
    elif [[ "$imp" == */* || "$imp" == *.* ]]; then
      err "$f imports @$imp, which does not exist (if it is not an import, put it in backticks)"
    fi # a bare @word is a mention, not an import
  done < <(imports "$f")
}
target() { # dir path: where an import written in a file in dir points
  case "$2" in "~/"*) echo "$HOME/${2#\~/}" ;; /* | [A-Za-z]:[/\\]*) echo "$2" ;; *) echo "$1/$2" ;; esac
}
scoped() { # rule file: true if its frontmatter has a paths: entry
  awk 'BEGIN { r = 1 } NR == 1 { if ($0 !~ /^---[[:space:]]*$/) exit; next }
       /^---[[:space:]]*$/ { exit } /^paths:/ { r = 0; exit } END { exit r }' "$1"
}
for f in CLAUDE.md CLAUDE.local.md; do [ ! -f "$f" ] || load "$f" 0; done
for f in .claude/rules/**/*.md; do scoped "$f" || load "$f" 0; done
[ "$total" -le "$MAX_LOADED_BYTES" ] || err "always-loaded docs total $total bytes (limit $MAX_LOADED_BYTES)"

[ "$fail" -eq 0 ] || { echo "check-docs: FAILED. Trim the docs; do not raise limits or bypass." >&2; exit 2; }
exit 0
