#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/corpus.txt" <<'DATA'
abc abc abc abc abc abc abc abc
abc abc abc abc abc abc abc abc
abc abc abc abc abc abc abc abc
DATA
LOG="$(NATIVEAI_THREADS=1 "$TRAINER" "$WORK/corpus.txt" "$WORK/model.naigpt" 1 16 4 8 12 0.0005 4 0 0.05)"
printf '%s\n' "$LOG"
INITIAL="$(echo "$LOG" | sed -n 's/.*Initial loss: \([^ ]*\).*/\1/p')"
FINAL="$(echo "$LOG" | sed -n 's/.*final loss: \([^ ]*\).*/\1/p')"
awk -v i="$INITIAL" -v f="$FINAL" 'BEGIN { exit !(i > f && i < 20 && f >= 0) }'
echo "GPT loss convergence with gradient accumulation and clipping: PASS"
