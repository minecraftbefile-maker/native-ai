#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"; RUNNER="$2"; WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/corpus.txt" <<'DATA'
A small language model predicts the next byte from the previous bytes. NativeAI is a C++ transformer training experiment.
The transformer uses causal self attention, multiple attention heads, RMS normalization, and a gated feed forward network.
Training updates model parameters with gradients and the Adafactor optimizer. A checkpoint stores the learned weights.
DATA
LOG="$("$TRAINER" "$WORK/corpus.txt" "$WORK/test.naigpt" 1 32 4 32 2 0.001 1 1)"
printf '%s\n' "$LOG"
echo "$LOG" | grep -q 'NATIVEAI 3.1 TRAINING COMPLETE'
INITIAL="$(echo "$LOG" | sed -n 's/.*Initial loss: \([^ ]*\).*/\1/p')"
FINAL="$(echo "$LOG" | sed -n 's/.*final loss: \([^ ]*\).*/\1/p')"
awk -v i="$INITIAL" -v f="$FINAL" 'BEGIN { exit !(i+0 > f+0) }'
test -s "$WORK/test.naigpt"
OUT="$("$RUNNER" "$WORK/test.naigpt" generate "NativeAI" 12 0.8)"
test -n "$OUT"
cat > "$WORK/sample.jsonl" <<'DATA'
{"instruction":"What is a transformer?","output":"A transformer is a neural network with attention."}
{"messages":[{"role":"user","content":"Explain training"},{"role":"assistant","content":"Training updates model weights."}]}
DATA
"$TRAINER" "$WORK/sample.jsonl" "$WORK/jsonl.naigpt" 1 32 4 32 1 0.0003 1 1 >/dev/null
test -s "$WORK/jsonl.naigpt"
COSINE_LOG="$("$TRAINER" "$WORK/corpus.txt" "$WORK/cosine.naigpt" 1 32 4 32 2 0.001 1 1 1.0 q4 - --cosine-lr)"
echo "$COSINE_LOG" | grep -q 'learning-rate schedule: per-epoch cosine'
test -s "$WORK/cosine.naigpt"
echo "GPT smoke: PASS (training loss decreased; checkpoint reload/generation; JSONL input)"
