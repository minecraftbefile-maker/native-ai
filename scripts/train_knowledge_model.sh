#!/usr/bin/env bash
# Deterministic hyperparameter sweep for the bundled 500k bilingual knowledge model.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${NATIVEAI_BUILD_DIR:-$ROOT/build}"
TRAIN="${NATIVEAI_TRAIN_DATA:-$ROOT/data/knowledge_training.jsonl}"
VALID="${NATIVEAI_VALID_DATA:-$ROOT/data/knowledge_validation.jsonl}"
OUT="${1:-$ROOT/models/knowledge-sweep}"
EPOCHS="${NATIVEAI_EPOCHS:-4}"
mkdir -p "$OUT"
for executable in nativeai-gpt-train nativeai-gpt-eval; do
  [[ -x "$BUILD/$executable" ]] || { echo "Missing $BUILD/$executable; build NativeAI first." >&2; exit 2; }
done
best_loss=""
best_model=""
for lr in 0.001 0.002 0.003 0.005 0.008; do
  tag="lr-${lr//./p}"
  model="$OUT/knowledge-500k-${tag}-${EPOCHS}ep.naigpt"
  if [[ ! -s "$model" || -e "$model.trainstate" ]]; then
    echo "=== Training $tag for $EPOCHS epochs ==="
    NATIVEAI_THREADS="${NATIVEAI_THREADS:-2}" "$BUILD/nativeai-gpt-train" \
      "$TRAIN" "$model" 3 96 4 128 "$EPOCHS" "$lr" 2 0 1.0 fp32 "$VALID"
    # A completed checkpoint no longer needs its resumable optimizer-state sidecar.
    rm -f "$model.trainstate"
  else
    echo "=== Reusing completed candidate $tag ==="
  fi
  report="$("$BUILD/nativeai-gpt-eval" "$model" "$VALID")"
  printf '%s\n' "$report"
  loss="$(sed -n 's/^Validation cross-entropy: \([0-9.]*\).*/\1/p' <<<"$report")"
  [[ -n "$loss" ]] || { echo 'Could not parse validation loss.' >&2; exit 1; }
  if [[ -z "$best_loss" ]] || awk -v a="$loss" -v b="$best_loss" 'BEGIN{exit !(a<b)}'; then
    best_loss="$loss"
    best_model="$model"
  fi
done
cp "$best_model" "$OUT/best-validation.naigpt"
printf 'Best validation loss: %s nats/byte-token\nSelected checkpoint: %s\n' "$best_loss" "$OUT/best-validation.naigpt"
