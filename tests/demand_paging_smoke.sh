#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"; PID=""
cleanup(){ [[ -n "$PID" ]] && kill "$PID" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j2 >/dev/null
# The repository contains a legacy NAINET01 MLP file; 1.2 requires NAITRF01.
./build/nativeai-neural-train data/core_knowledge.jsonl "$TMP/test.naitrf" 1 0.01 8 32 >/dev/null
MODEL="$TMP/test.naitrf"
# Loading must map the file without allocating a second heap copy of its tensors.
./build/nativeai-neural-run "$MODEL" serve --port 18771 --threads 2 >"$TMP/server.log" 2>&1 & PID=$!
for _ in $(seq 1 80); do curl -fsS http://127.0.0.1:18771/health >"$TMP/health" 2>/dev/null && break; sleep .1; done
grep -q '"model_storage":"read-only-demand-paged-mmap"' "$TMP/health"
grep -q '"tensor_heap_copy_bytes":0' "$TMP/health"
MAPPED="$(sed -n 's/.*"mapped_bytes":\([0-9][0-9]*\).*/\1/p' "$TMP/health")"
[[ -n "$MAPPED" && "$MAPPED" -gt 0 ]]
# Inference reads the mapped tensors directly; no eager vector copy is created.
curl -fsS http://127.0.0.1:18771/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"Question: NativeAI? Answer:","max_tokens":24,"temperature":0.2}' >"$TMP/out"
grep -q 'text_completion' "$TMP/out"
# Truncated/corrupt model files must fail cleanly.
head -c 40 "$MODEL" > "$TMP/truncated.nainet"
if ./build/nativeai-neural-run "$TMP/truncated.nainet" generate test >/dev/null 2>&1; then
  echo 'FAIL: truncated model unexpectedly loaded' >&2; exit 1
fi
printf 'PASS | demand-paged model mapping | mapped bytes=%s | tensor heap copy=0 | inference OK | corrupt file rejected\n' "$MAPPED"
