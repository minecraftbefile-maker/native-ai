#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
printf 'abc xyz abc xyz abc xyz abc xyz abc xyz abc xyz\n' > "$WORK/corpus.txt"
LOG="$(NATIVEAI_THREADS=1 "$TRAINER" "$WORK/corpus.txt" "$WORK/model.naigpt" 1 32 4 32 10 0.0003 4 0 1.0)"
printf '%s\n' "$LOG"
INITIAL="$(printf '%s\n' "$LOG" | sed -n 's/.*Initial loss: \([^ ]*\).*/\1/p')"
FINAL="$(printf '%s\n' "$LOG" | sed -n 's/.*final loss: \([^ ]*\).*/\1/p')"
awk -v i="$INITIAL" -v f="$FINAL" 'BEGIN { exit !(i > 6.49 && i < 6.53 && f > 4.05 && f < 4.25 && f < i) }'
echo "GPT attention-to-residual gradient regression: PASS"
