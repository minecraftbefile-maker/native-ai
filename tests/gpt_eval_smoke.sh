#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"; EVAL="$2"; WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
printf 'Question: What is the Solar System?\nAnswer: The Solar System contains the Sun and the objects that orbit it.\n' > "$WORK/train.txt"
printf 'Question: What is a light-year?\nAnswer: A light-year is a distance that light travels in one year.\n' > "$WORK/validation.txt"
LOG="$("$TRAINER" "$WORK/train.txt" "$WORK/q4.naigpt" 1 32 4 32 1 0.001 1 1 1.0 4 "$WORK/validation.txt")"
printf '%s\n' "$LOG"
echo "$LOG" | grep -q 'Validation initial loss:'
echo "$LOG" | grep -q 'NATIVEAI 3.1 TRAINING COMPLETE'
OUT="$("$EVAL" "$WORK/q4.naigpt" "$WORK/validation.txt")"
printf '%s\n' "$OUT"
echo "$OUT" | grep -q 'Validation cross-entropy:'
