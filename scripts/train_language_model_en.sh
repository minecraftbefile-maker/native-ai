#!/usr/bin/env bash
# Train NativeAI's own decoder-only Transformer with next-token prediction.
# This pipeline does not query or build a retrieval database.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${NATIVEAI_BUILD_DIR:-$ROOT/build}"
DATA="$ROOT/data/pretraining-en/qa-split"
OUT="${1:-$ROOT/models/pretraining-en/nativeai-en-language-model.naigpt}"
EPOCHS="${NATIVEAI_EPOCHS:-4}"
LR="${NATIVEAI_LR:-0.0008}"
VOCAB="${NATIVEAI_BPE_VOCAB:-512}"
ACCUM="${NATIVEAI_GRAD_ACCUM:-2}"
THREADS="${NATIVEAI_THREADS:-2}"

for exe in nativeai-gpt-train nativeai-gpt-run nativeai-gpt-eval; do
  [[ -x "$BUILD/$exe" ]] || { echo "Missing $BUILD/$exe; build NativeAI first." >&2; exit 2; }
done

[[ -s "$DATA/train.txt" && -s "$DATA/validation.txt" ]] || {
  echo "Missing prepared English train/validation text files." >&2
  exit 2
}

if ! [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || ! [[ "$ACCUM" =~ ^[1-9][0-9]*$ ]] || \
   ! awk -v lr="$LR" 'BEGIN{exit !(lr>0 && lr<=0.01)}'; then
  echo "Invalid training settings: epochs, grad accumulation, or learning rate." >&2
  exit 2
fi

mkdir -p "$(dirname "$OUT")"

TRAIN_ARGS=(
  "$DATA/train.txt" "$OUT" 2 128 4 128 "$EPOCHS" "$LR" "$ACCUM" 0 1.0 fp32
  "$DATA/validation.txt" --bpe-vocab "$VOCAB"
)

# Cosine decay is deterministic and includes a short warmup for the small English run.
# Set NATIVEAI_COSINE_LR=0 to retain a constant learning rate.
if [[ "${NATIVEAI_COSINE_LR:-1}" != 0 ]]; then
  TRAIN_ARGS+=(--cosine-lr)
fi

NATIVEAI_THREADS="$THREADS" "$BUILD/nativeai-gpt-train" "${TRAIN_ARGS[@]}"

echo
echo "Sample autoregressive generation (not retrieval):"
NATIVEAI_THREADS="$THREADS" "$BUILD/nativeai-gpt-run" "$OUT" generate \
  $'User: What is astronomy?\nAssistant:' 64 0.2 16 0.9 1.05 42
