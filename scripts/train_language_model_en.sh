#!/usr/bin/env bash
# Train NativeAI's own decoder-only Transformer with next-token prediction.
# This pipeline does not query or build a retrieval database.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${NATIVEAI_BUILD_DIR:-$ROOT/build}"
DATA="$ROOT/data/pretraining-en/qa-split"
OUT="${1:-$ROOT/models/pretraining-en/nativeai-en-language-model.naigpt}"
EPOCHS="${NATIVEAI_EPOCHS:-2}"
LR="${NATIVEAI_LR:-0.0008}"
VOCAB="${NATIVEAI_BPE_VOCAB:-512}"
for exe in nativeai-gpt-train nativeai-gpt-run nativeai-gpt-eval; do
  [[ -x "$BUILD/$exe" ]] || { echo "Missing $BUILD/$exe; build NativeAI first." >&2; exit 2; }
done
[[ -s "$DATA/train.txt" && -s "$DATA/validation.txt" ]] || {
  echo "Missing prepared English train/validation text files." >&2; exit 2;
}
mkdir -p "$(dirname "$OUT")"
NATIVEAI_THREADS="${NATIVEAI_THREADS:-2}" "$BUILD/nativeai-gpt-train" \
  "$DATA/train.txt" "$OUT" 2 128 4 128 "$EPOCHS" "$LR" 1 0 1.0 fp32 \
  "$DATA/validation.txt" --bpe-vocab "$VOCAB"
echo
echo "Sample autoregressive generation (not retrieval):"
"$BUILD/nativeai-gpt-run" "$OUT" generate $'User: What is astronomy?\nAssistant:' 64 0.2 16 0.9 1.05 42
