#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="$(mktemp -d)"; PID=""
cleanup(){ [[ -n "$PID" ]] && kill "$PID" 2>/dev/null || true; rm -rf "$TMP"; }
trap cleanup EXIT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build -j2 >/dev/null
./build/nativeai-train data/core_knowledge.jsonl "$TMP/test.naimodel" | grep -F 'Records learned: 60'
./build/nativeai-run "$TMP/test.naimodel" ask 'What is JSONL?' | grep -F 'one independent JSON value'
./build/nativeai-run "$TMP/test.naimodel" ask 'ما اسمك؟' | grep -F 'اسمي NativeAI'
if ./build/nativeai-run "$TMP/test.naimodel" ask 'test' --max-memory-mb 0 >/dev/null 2>&1; then echo 'zero memory limit should fail' >&2; exit 1; fi
./build/nativeai-run "$TMP/test.naimodel" serve --port 18766 --threads 2 --max-memory-mb 8 >"$TMP/server.log" 2>&1 & PID=$!
for _ in $(seq 1 40); do curl -fsS http://127.0.0.1:18766/health >"$TMP/health" 2>/dev/null && break; sleep .15; done
grep -F '"status":"ok"' "$TMP/health"
curl -fsS http://127.0.0.1:18766/v1/completions -H 'Content-Type: application/json' -d '{"prompt":"What is JSONL?"}' >"$TMP/completion"
grep -F '"object":"text_completion"' "$TMP/completion"
grep -F 'one independent JSON value' "$TMP/completion"
curl -fsS http://127.0.0.1:18766/v1/tokenize -H 'Content-Type: application/json' -d '{"text":"What is JSONL?"}' >"$TMP/tokens"
grep -F '"object":"tokenization"' "$TMP/tokens"
grep -F '"decoded":"What is JSONL?"' "$TMP/tokens"
grep -F '"usage":{"prompt_tokens":3' "$TMP/completion"
curl -fsS http://127.0.0.1:18766/v1/completions -H 'Content-Type: application/json' -d '{"prompt":"What is JSONL?","max_tokens":5}' >"$TMP/limited"
grep -Eq '"completion_tokens":[0-5]' "$TMP/limited"
curl -fsS http://127.0.0.1:18766/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"ما اسمك؟"}]}' >"$TMP/chat"
grep -F '"object":"chat.completion"' "$TMP/chat"
grep -F 'اسمي NativeAI' "$TMP/chat"
echo 'FINAL RESULT: trainer + runtime + health + completions + chat completions all passed.'
