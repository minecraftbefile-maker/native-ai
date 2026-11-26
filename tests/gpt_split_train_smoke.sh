#!/usr/bin/env bash
set -euo pipefail
SPLIT="$1"
RUN="$2"
BIN_DIR="$(dirname "$SPLIT")"
TRAIN="$BIN_DIR/nativeai-gpt-train"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
for i in $(seq 1 24); do
  printf 'Fact %02d: Earth orbits the Sun. Water is H2O. Number %02d.\n' "$i" "$i" >> "$TMP/corpus.txt"
done
"$SPLIT" "$TMP/corpus.txt" "$TMP/merged.naigpt" 3 1 16 4 16 1 0.0003 1 0 1.0 q4 > "$TMP/split.log"
grep -q 'NATIVEAI PARAMETER-SPLIT TRAINING COMPLETE' "$TMP/split.log"
test -s "$TMP/merged.naigpt"
test -s "$TMP/merged.naigpt.branches/round-00/branch-00.naigpt"
test -s "$TMP/merged.naigpt.branches/round-00/branch-01.naigpt"
test -s "$TMP/merged.naigpt.branches/round-00/branch-02.naigpt"
"$SPLIT" "$TMP/corpus.txt" "$TMP/merged.naigpt" 3 1 16 4 16 1 0.0003 1 0 1.0 q4 > "$TMP/resume.log"
test "$(grep -c 'Skipping verified completed branch' "$TMP/resume.log")" -eq 6
"$RUN" "$TMP/merged.naigpt" generate 'Earth' 1 0.8 >/dev/null
"$TRAIN" "$TMP/corpus.txt" "$TMP/continued.naigpt" 1 16 4 16 1 0.0003 1 0 1.0 q4 - --init-from "$TMP/merged.naigpt" > "$TMP/continue.log"
grep -q 'Initialized training from existing checkpoint' "$TMP/continue.log"
test -s "$TMP/continued.naigpt"
"$SPLIT" "$TMP/corpus.txt" "$TMP/warm-merged.naigpt" 2 1 16 4 16 1 0.0003 1 0 1.0 q4 - --init-from "$TMP/merged.naigpt" > "$TMP/warm.log"
grep -q 'NATIVEAI PARAMETER-SPLIT TRAINING COMPLETE' "$TMP/warm.log"
grep -q 'Initialized training from existing checkpoint' "$TMP/warm.log"
test -s "$TMP/warm-merged.naigpt"
"$SPLIT" "$TMP/corpus.txt" "$TMP/merged-q2.naigpt" 2 1 16 4 16 1 0.0003 1 0 1.0 q2 > "$TMP/q2.log"
grep -q 'Precision selected before training: q2' "$TMP/q2.log"
test -s "$TMP/merged-q2.naigpt"
printf 'split training + Q4-from-init + merge smoke: PASS\n'
