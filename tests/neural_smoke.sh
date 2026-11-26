#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"; PID=""
cleanup(){ [[ -n "$PID" ]] && kill "$PID" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j2 >/dev/null
./build/nativeai-neural-train data/core_knowledge.jsonl "$TMP/model.nainet" 2 0.02 8 32 | tee "$TMP/train.log"
grep -F 'Records: 60 | supervised pairs: 60 | rejected: 0' "$TMP/train.log"
grep -F 'SGD steps:' "$TMP/train.log"
./build/nativeai-neural-run "$TMP/model.nainet" generate 'Question: What is JSONL? Answer:' --tokens 32 --temperature 0.2 > "$TMP/generation"
test -s "$TMP/generation"
printf 'PASS | neural model generation (%s bytes)\n' "$(wc -c < "$TMP/generation")"
./build/nativeai-neural-run "$TMP/model.nainet" generate 'What is NativeAI?' --tokens 64 > "$TMP/known-answer" 2>/dev/null
grep -F 'NativeAI is a local knowledge assistant.' "$TMP/known-answer"
./build/nativeai-neural-run "$TMP/model.nainet" generate 'What is fine tuning?' --tokens 64 > "$TMP/unknown-answer" 2>/dev/null
grep -F "I don't have a sufficiently relevant answer" "$TMP/unknown-answer"
./build/nativeai-neural-run "$TMP/model.nainet" serve --port 18769 --threads 10 >"$TMP/server.log" 2>&1 & PID=$!
for _ in $(seq 1 60); do curl -fsS http://127.0.0.1:18769/health >"$TMP/health" 2>/dev/null && break; sleep .1; done
grep -F 'NativeAI-Neural' "$TMP/health"
curl -fsS http://127.0.0.1:18769/v1/models | grep -F 'nativeai-neural'
curl -fsS http://127.0.0.1:18769/v1/completions -H 'Content-Type: application/json' -d '{"prompt":"Question: What is JSONL? Answer:","max_tokens":24,"temperature":0.2}' > "$TMP/completion"
grep -F 'text_completion' "$TMP/completion"
curl -fsS http://127.0.0.1:18769/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is NativeAI?"}],"max_tokens":16}' > "$TMP/chat"
grep -F 'chat.completion' "$TMP/chat"
grep -F 'NativeAI is a local knowledge assistant.' "$TMP/chat"
pids=()
for i in $(seq 1 10); do
  (curl -sS -o "$TMP/request.$i" -w '%{http_code}' http://127.0.0.1:18769/v1/completions -H 'Content-Type: application/json' --data-binary "{\"prompt\":\"Concurrent prompt number $i with some extra context\",\"max_tokens\":80}" > "$TMP/status.$i") & pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
for i in $(seq 1 10); do [[ "$(cat "$TMP/status.$i")" == 200 ]]; grep -q 'text_completion' "$TMP/request.$i"; done
metrics="$(curl -fsS http://127.0.0.1:18769/metrics)"
echo "Concurrent neural requests: 10/10"
echo "Neural runtime metrics: $metrics"
grep -F '"completed_requests":12' <<< "$metrics" >/dev/null || grep -Eq '"completed_requests":[1-9][0-9]+' <<< "$metrics"
echo 'PASS | native neural train/load/generate/OpenAI API/multi-request runtime'
