#!/usr/bin/env bash
set -euo pipefail
FIXTURE="$1"; TRAINER="$2"; WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/corpus.txt" <<'DATA'
NativeAI is an independently trained decoder transformer. It predicts the next byte using context.
DATA
OUT="$WORK/resume.naigpt"
"$FIXTURE" "$WORK/corpus.txt" "$OUT.trainstate"
LOG="$("$TRAINER" "$WORK/corpus.txt" "$OUT" 1 16 4 8 2 0.0003 2 1)"
printf '%s\n' "$LOG"
echo "$LOG" | grep -q 'Resuming from completed epoch 1 / 2'
test -s "$OUT"
test ! -e "$OUT.trainstate"
# A state created for different corpus contents must never be resumed.
OUT2="$WORK/changed.naigpt"
"$FIXTURE" "$WORK/corpus.txt" "$OUT2.trainstate"
echo 'Changed corpus content.' >> "$WORK/corpus.txt"
if "$TRAINER" "$WORK/corpus.txt" "$OUT2" 1 16 4 8 2 0.0003 2 1 >"$WORK/mismatch.log" 2>&1; then
  echo 'trainer accepted a changed dataset during resume' >&2; exit 1
fi
grep -q 'dataset changed' "$WORK/mismatch.log"
OUT3="$WORK/sharded-resume.naigpt"
"$FIXTURE" "$WORK/corpus.txt" "$OUT3.trainstate" 1 2
LOG3="$("$TRAINER" "$WORK/corpus.txt" "$OUT3" 1 16 4 8 2 0.0003 2 0 1.0 fp32 - --shard-index 1 --shard-count 2)"
printf '%s\n' "$LOG3"
echo "$LOG3" | grep -q 'Resuming from completed epoch 1 / 2'
echo "$LOG3" | grep -q 'parameter_shard=2/2'
test -s "$OUT3"
test ! -e "$OUT3.trainstate"
echo 'CLI resume and dataset fingerprint guard: PASS'
