#!/usr/bin/env bash
set -euo pipefail
TRAINER="$1"
INIT_FIXTURE="$2"
PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import torch' >/dev/null 2>&1; then
  echo "SKIP: PyTorch is not installed in the selected Python environment."
  exit 77
fi
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
LAYERS="${NATIVEAI_PARITY_LAYERS:-1}"
WIDTH="${NATIVEAI_PARITY_WIDTH:-32}"
HEADS="${NATIVEAI_PARITY_HEADS:-4}"
CONTEXT="${NATIVEAI_PARITY_CONTEXT:-32}"
EPOCHS="${NATIVEAI_PARITY_EPOCHS:-10}"
ACCUM="${NATIVEAI_PARITY_ACCUM:-4}"
LR="${NATIVEAI_PARITY_LR:-0.0003}"
CLIP="${NATIVEAI_PARITY_CLIP:-1.0}"
printf 'abc xyz abc xyz abc xyz abc xyz abc xyz abc xyz\n' > "$WORK/corpus.txt"
"$INIT_FIXTURE" "$WORK/initial.naigpt" "$LAYERS" "$WIDTH" "$HEADS" "$CONTEXT" "$ACCUM" "$LR" "$CLIP"
NATIVE_LOG="$(NATIVEAI_THREADS=1 "$TRAINER" "$WORK/corpus.txt" "$WORK/native.naigpt" "$LAYERS" "$WIDTH" "$HEADS" "$CONTEXT" "$EPOCHS" "$LR" "$ACCUM" 0 "$CLIP")"
printf '%s\n' "$NATIVE_LOG"
TORCH_LOG="$(OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NATIVEAI_PARITY_LAYERS="$LAYERS" NATIVEAI_PARITY_WIDTH="$WIDTH" NATIVEAI_PARITY_HEADS="$HEADS" NATIVEAI_PARITY_CONTEXT="$CONTEXT" NATIVEAI_PARITY_EPOCHS="$EPOCHS" NATIVEAI_PARITY_ACCUM="$ACCUM" NATIVEAI_PARITY_LR="$LR" NATIVEAI_PARITY_CLIP="$CLIP" "$PYTHON" "$(dirname "$0")/pytorch_parity.py" "$WORK/corpus.txt" "$WORK/initial.naigpt")"
printf '%s\n' "$TORCH_LOG"
NATIVE_INITIAL="$(printf '%s\n' "$NATIVE_LOG" | sed -n 's/.*Initial loss: \([^ ]*\).*/\1/p')"
NATIVE_FINAL="$(printf '%s\n' "$NATIVE_LOG" | sed -n 's/.*final loss: \([^ ]*\).*/\1/p')"
TORCH_INITIAL="$(printf '%s\n' "$TORCH_LOG" | sed -n 's/.*initial_loss=\([^ ]*\).*/\1/p')"
TORCH_FINAL="$(printf '%s\n' "$TORCH_LOG" | sed -n 's/.*final_loss=\([^ ]*\).*/\1/p')"
awk -v ni="$NATIVE_INITIAL" -v ti="$TORCH_INITIAL" -v nf="$NATIVE_FINAL" -v tf="$TORCH_FINAL" 'BEGIN { di=ni-ti; if(di<0)di=-di; df=nf-tf; if(df<0)df=-df; exit !(di<0.0001 && df<0.0001) }'
echo "NativeAI/PyTorch controlled parity: PASS (initial and final loss differ by < 0.0001)"
