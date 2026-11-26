#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"; WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
printf 'do not allocate a huge model' > "$WORK/input.txt"
set +e
OUT="$("$TRAINER" "$WORK/input.txt" "$WORK/should-not-exist.naigpt" 32 4096 32 2048 1 0.0003 16 8 2>&1)"
CODE=$?
set -e
printf '%s\n' "$OUT"
test "$CODE" -eq 3
echo "$OUT" | grep -q 'estimated_training_peak='
echo "$OUT" | grep -q 'Refusing allocation'
test ! -e "$WORK/should-not-exist.naigpt"
echo "Large-model memory preflight: PASS"
