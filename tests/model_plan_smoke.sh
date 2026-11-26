#!/usr/bin/env bash
set -euo pipefail
BIN="${1:-./build/nativeai-model-plan}"
TMP="${TMPDIR:-/tmp}/nativeai-plan-$$"
trap 'rm -f "$TMP"*' EXIT
"$BIN" --layers 12 --width 768 --heads 12 --context 2048 --vocab 32000 --batch 8 --microbatch 1 --precision fp16 --train-precision bf16 --optimizer adafactor --activation-checkpointing --memory-gib 8 --write "$TMP.json" > "$TMP.txt"
grep -q 'gradient accumulation steps: 8' "$TMP.txt"
grep -q 'optimizer: adafactor' "$TMP.txt"
grep -q 'training precision: bf16' "$TMP.txt"
grep -q 'Activation checkpointing: enabled' "$TMP.txt"
grep -q 'NAI-OWN-TRANSFORMER-2' "$TMP.json"
"$BIN" --layers 12 --width 768 --heads 12 --context 2048 --vocab 32000 --batch 1 --microbatch 1 --optimizer adamw > "$TMP.adamw"
"$BIN" --layers 12 --width 768 --heads 12 --context 2048 --vocab 32000 --batch 1 --microbatch 1 --optimizer adafactor > "$TMP.adafactor"
adamw=$(sed -n 's/^Optimizer state: //p' "$TMP.adamw")
adafactor=$(sed -n 's/^Optimizer state: //p' "$TMP.adafactor")
# Compare numeric byte counts via a small deterministic parser in awk.
if ! awk -v a="$adamw" -v b="$adafactor" 'BEGIN { split(a,x," "); split(b,y," "); unit["B"]=1; unit["KiB"]=1024; unit["MiB"]=1048576; unit["GiB"]=1073741824; if (!(x[2] in unit) || !(y[2] in unit)) exit 2; exit !((x[1]*unit[x[2]]) > (y[1]*unit[y[2]])) }'; then
  echo 'Adafactor should use less optimizer state than AdamW' >&2; exit 1
fi
if "$BIN" --layers 4 --width 770 --heads 12 >/dev/null 2>&1; then echo 'invalid head dimension unexpectedly accepted' >&2; exit 1; fi
if "$BIN" --batch 2 --microbatch 4 >/dev/null 2>&1; then echo 'microbatch larger than batch unexpectedly accepted' >&2; exit 1; fi
if "$BIN" --optimizer invalid >/dev/null 2>&1; then echo 'invalid optimizer unexpectedly accepted' >&2; exit 1; fi
echo 'Native model planner smoke test: PASS'
